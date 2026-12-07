"""Tests the variant generator, the variants script helpers and the prompt requirements (fake client, no network)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import variants as V
from cmr.module5.check import check_blocked, check_out_of_scope, extract_numbers_with_units
from cmr.module5.generate import generate
from cmr.module5.inputs import DeidFailure, prepare_input
from cmr.module5.prompt import (
    EXAMPLES,
    FIXED_SCOPE_SENTENCE,
    RV_BLOCKED_SENTENCE,
    build_case_text,
    build_system_prompt,
)

from conftest import GOOD_A  # noqa: E402

NAMES = V.variant_names()
RUN_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "run_module5_variants.py"


def test_there_are_enough_variants():
    assert len(NAMES) >= 14
    assert {"low_lvef_28", "mild_low_lvef_45", "lv_dilation", "high_lv_mass", "rv_dilation", "low_rvef", "blocked_rv",
            "no_height_weight", "indication_and_history", "phone_and_name_in_indication",
            "age_17", "candidate_null", "hcm_candidate", "minf_candidate", "female_patient"} <= set(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_variant_input_validation(name):
    data = V.make_variant(name)
    if V.expectation(name) == "fail_input":
        with pytest.raises(DeidFailure):
            prepare_input(data)
    else:
        clean, replaced = prepare_input(data)
        assert (replaced > 0) == (V.expectation(name) == "masked")
        assert clean["retrieval_query"]


@pytest.mark.parametrize("name", NAMES)
def test_variant_is_internally_consistent(name):
    data = V.make_variant(name)
    by_key = {m["key"]: m for m in data["metrics"]}
    for m in data["metrics"]:
        expected = "low" if m["value"] < m["ref_low"] else "high" if m["value"] > m["ref_high"] else "normal"
        assert m["status"] == expected, (name, m["key"])
        assert m["mark"] == {"normal": "正常", "high": "↑ 偏高", "low": "↓ 偏低"}[expected]
    assert [m["key"] for m in data["findings"]] == [m["key"] for m in data["metrics"] if m["status"] != "normal"]
    assert not set(data["blocked_keys"]) & set(by_key)
    assert set(data["blocked_keys"]) | set(by_key) == set(V._META)
    assert set(data["blocked_reasons"]) == set(data["blocked_keys"])
    codes = {a["code"] for a in data["abnormal_findings"]}
    assert ("LV_SYS_DYSFUNCTION" in codes) == ("lvef" in by_key and by_key["lvef"]["status"] == "low")
    assert ("RV_SYS_DYSFUNCTION" in codes) == ("rvef" in by_key and by_key["rvef"]["status"] == "low")
    if "lv_edv" in by_key and "lv_esv" in by_key and "lv_sv" in by_key:
        assert abs(by_key["lv_sv"]["value"] - (by_key["lv_edv"]["value"] - by_key["lv_esv"]["value"])) < 0.15
    rc = data["research_candidate"]
    assert (rc["top_candidate"] is None) == (not rc["candidate_ranking"])
    if rc["top_candidate_zh"]:
        assert rc["top_candidate_zh"] in data["system_conclusion"] and rc["top_candidate_zh"] in data["retrieval_query"]


def test_variant_specifics():
    d = {n: V.make_variant(n) for n in NAMES}
    assert {m["key"]: m for m in d["low_lvef_28"]["metrics"]}["lvef"]["value"] == 28.0
    assert "LV_DILATION" in {a["code"] for a in d["lv_dilation"]["abnormal_findings"]}
    assert "MYO_HYPERTROPHY" in {a["code"] for a in d["high_lv_mass"]["abnormal_findings"]}
    assert "RV_DILATION" in {a["code"] for a in d["rv_dilation"]["abnormal_findings"]}
    assert "RV_SYS_DYSFUNCTION" in {a["code"] for a in d["low_rvef"]["abnormal_findings"]}
    assert len(d["blocked_rv"]["blocked_keys"]) == 7
    assert "blocked_lvef_only" not in d  # LVEF blocked gives assessable=false. A defensive unit test covers it.
    assert {"co", "ci", "lv_edvi", "mass_index"} <= set(d["no_height_weight"]["blocked_keys"])
    assert d["female_patient"]["patient"]["sex"] == "女" and d["female_patient"]["metrics"][0]["ref_sex"] == "F"
    assert d["age_17"]["patient"]["age"] == 17
    assert d["candidate_null"]["research_candidate"]["top_candidate"] is None
    assert d["hcm_candidate"]["research_candidate"]["top_candidate"] == "HCM"
    assert d["minf_candidate"]["research_candidate"]["top_candidate"] == "MINF"
    assert d["no_indication_no_history"]["patient"]["indication"] is None


def test_variants_are_independent_copies():
    a = V.make_variant("all_normal")
    a["metrics"].clear()
    assert V.make_variant("all_normal")["metrics"]


def test_age_17_fails_without_a_call(index_dir, arms_config, fake_client_cls, make_factory):
    factory, calls = make_factory(fake_client_cls(GOOD_A))
    result = generate(V.make_variant("age_17"), index_dir=index_dir, client_factory=factory, config_path=arms_config)
    assert result["status"] == "failed" and "under 18" in result["note"] and calls == []


def test_phone_and_name_are_never_sent(index_dir, arms_config, fake_client_cls, make_factory):
    client = fake_client_cls(GOOD_A)
    factory, _ = make_factory(client)
    generate(V.make_variant("phone_and_name_in_indication"), index_dir=index_dir, client_factory=factory, config_path=arms_config)
    assert client.prompts
    for prompt in client.prompts:
        sent = prompt.system_prompt + prompt.user_prompt
        assert "王小明" not in sent and "0912" not in sent and "345-678" not in sent
        assert "胸痛評估" in sent


# --- prompt requirements ------------------------------------------------------------------------------

def test_prompt_has_the_fixed_sentence_and_the_marker_requirement(fixture_input):
    clean, _ = prepare_input(fixture_input("a_all_normal.json"))
    text = build_case_text(clean)
    assert FIXED_SCOPE_SENTENCE in text
    assert FIXED_SCOPE_SENTENCE == "本系統只有短軸 cine 影像，未評估 LGE（疤痕與纖維化）、T1／T2、灌流、血流、瓣膜、冠狀動脈、心包膜與心律。"
    assert "「建議的後續檢查方向」這一段至少要有一個引用編號" in text
    assert "最一般的段落（報告規範或參考值）當作一般背景" in text and "不可編造引用" in text
    assert "說明" in text and "第一句" in text
    assert RV_BLOCKED_SENTENCE not in text  # nothing is blocked


def test_prompt_for_a_blocked_ventricle(fixture_input):
    clean, _ = prepare_input(fixture_input("c_rv_blocked.json"))
    text = build_case_text(clean)
    assert RV_BLOCKED_SENTENCE == "右心室指標因品質檢查未通過，本次未評估。"
    assert f"原樣照抄：{RV_BLOCKED_SENTENCE}" in text
    assert "結論與建議兩段完全不要提到這些指標，也不要提到它們所屬的心室" in text


def test_prompt_for_one_blocked_metric():
    clean, _ = prepare_input(V.build_variant(blocked={"lvef": V.QC_REASON}))
    text = build_case_text(clean)
    assert "左心室射出分率因品質檢查未通過或無法計算，本次未評估。" in text
    assert RV_BLOCKED_SENTENCE not in text


def test_prompt_for_no_height_weight_names_every_blocked_metric():
    clean, _ = prepare_input(V.make_variant("no_height_weight"))
    sentence = [l for l in build_case_text(clean).splitlines() if l.startswith("5. ")][0]
    for name in ("LVEDV 指數", "左心室心輸出量", "心臟指數", "LVM 指數"):
        assert name in sentence


def test_the_sentences_pass_the_checks(fixture_input):
    assert check_out_of_scope(FIXED_SCOPE_SENTENCE)["ok"]
    clean, _ = prepare_input(fixture_input("c_rv_blocked.json"))
    assert check_blocked(RV_BLOCKED_SENTENCE, clean)["ok"]
    assert check_out_of_scope(EXAMPLES)["ok"]


def test_system_prompt_keeps_the_spec_rules_and_has_two_examples():
    system = build_system_prompt([])
    for rule in ("1. 不可以下診斷", "5. 「未評估的指標」清單內的指標", "9. 以下限制全部適用："):
        assert rule in system
    assert system.count("範例一（全部正常）") == 1 and system.count("範例二（有異常）") == 1
    assert system.count(FIXED_SCOPE_SENTENCE) == 2
    assert "[<編號>]" in EXAMPLES


def test_examples_hold_no_number_with_a_unit():
    # Placeholders only: no example number can match an input value by chance.
    assert extract_numbers_with_units(EXAMPLES) == []
    import re

    assert not re.search(r"\d+(?:\.\d+)?\s*(?:%|mL|g|mm)", EXAMPLES)


# --- script ---------------------------------------------------------------------------------------------

def _script():
    spec = importlib.util.spec_from_file_location("run_module5_variants", RUN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_judges_the_outcomes():
    script = _script()
    assert script.judge("all_normal", {"status": "done"})
    assert not script.judge("all_normal", {"status": "failed"})
    assert script.judge("age_17", {"status": "failed", "prompt": None})
    assert not script.judge("age_17", {"status": "done", "prompt": "x"})
    assert script.judge("phone_and_name_in_indication", {"status": "failed", "prompt": "胸痛評估"})
    assert not script.judge("phone_and_name_in_indication", {"status": "done", "prompt": "電話 0912-345-678"})


def test_script_rejects_an_unknown_variant(capsys):
    assert _script().main(["--only", "nope"]) == 2
    assert "unknown variant" in capsys.readouterr().err
