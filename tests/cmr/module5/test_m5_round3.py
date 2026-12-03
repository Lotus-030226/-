"""Number extraction with odd spellings, the disease-name rule in the prompt, and the debug text."""
from __future__ import annotations

import json
import sys

import pytest

import variants as V
from cmr.module5.check import check_numbers, extract_numbers_with_units
from cmr.module5.cli import main as cli_main
from cmr.module5.generate import generate
from cmr.module5.inputs import prepare_input
from cmr.module5.prompt import HARD_RULES, build_case_text, build_system_prompt

from conftest import GOOD_A  # noqa: E402

gen_module = sys.modules["cmr.module5.generate"]


@pytest.fixture
def mass_input():
    return V.make_variant("high_lv_mass")  # LVMI 103.2 g/m², LVM 190.0 g


@pytest.mark.parametrize(
    "text",
    [
        "LVMI 為 103.2 g/m²",
        "（103.2 g/m²）",
        "高於 [1] 參考上限 75 g/m²，為103.2g/m²",
        "LVMI為103.2 g/m²",
        "1. LVMI 103.2 g/m²",
        "LVMI 為 103.2 g /m²",
        "LVMI 為 103.2 g/m2",
        "LVMI 為 １０３．２ g/m²",
        "LVMI 為 𝟏𝟎𝟑.2 g/m²",  # mathematical digits
        "LVMI 為 103.2 g/m²",
    ],
)
def test_a_good_number_is_read_whole(text, mass_input):
    items = extract_numbers_with_units(text)
    assert items and all(not i.get("bad") for i in items)
    assert 103.2 in [i["value"] for i in items]


@pytest.mark.parametrize(
    "text",
    [
        "LVMI 為 1 03.2 g/m²",  # a space inside the number
        "LVMI 為 1​03.2 g/m²",  # a zero-width space inside the number
        "LVMI 為 ¹03.2 g/m²",
        "LVMI 為 1,03.2 g/m²",
        "LVMI 為 1.03.2 g/m²",
        "LVMI 為 103,2 g/m²",
    ],
)
def test_a_cut_number_is_a_mismatch_not_a_smaller_number(text, mass_input):
    result = check_numbers(text, mass_input)
    assert not result["ok"]
    assert any("格式錯誤" in item for item in result["items"])


def test_value_in_a_reference_sentence_passes(mass_input):
    ok = "左心室心肌質量 LVM 為 190.0 g，LVM 指數 LVMI 為 103.2 g/m²（參考範圍 36–75 g/m²），高於參考範圍 [1]。"
    assert check_numbers(ok, mass_input, n_citations=1, passages=["background"])["ok"]
    assert not check_numbers(ok.replace("103.2", "103.9"), mass_input, n_citations=1, passages=["background"])["ok"]


# --- prompt: disease names -------------------------------------------------------------------------

def test_system_prompt_has_the_hard_rule_and_two_pairs():
    system = build_system_prompt([])
    assert HARD_RULES in system
    assert "研究候選為「X」（非診斷）。" in system and "全文只出現一次" in system
    assert system.count("不好：") == 2 and system.count("好：") >= 2
    assert "左心室舒張末期容積指數高於參考範圍" in system
    assert "不要使用「肥厚」「變薄」" in system
    assert "1. 不可以下診斷" in system  # the spec rules are still there


def test_user_prompt_names_the_candidate_once():
    clean, _ = prepare_input(V.make_variant("lv_dilation"))
    text = build_case_text(clean)
    assert "研究候選為「擴張型心肌病變（DCM）」（非診斷）。" in text and "全文只寫一次" in text
    # The candidate row no longer carries a sentence with the disease name for the model to copy.
    row = text.split("【研究候選對應的說明重點】")[1].split("【撰寫要求")[0]
    assert "擴張型" not in row and "建議說明的量測" in row


def test_user_prompt_without_candidate_forbids_disease_names():
    clean, _ = prepare_input(V.make_variant("candidate_null"))
    text = build_case_text(clean)
    assert "本次沒有研究候選：全文不寫任何疾病名稱" in text
    assert "研究候選為「" not in text


# --- debug text ------------------------------------------------------------------------------------

def test_last_text_only_with_debug(index_dir, arms_config, fake_client_cls, make_factory):
    bad = "病人患有心臟病 [1]。"  # fails the checks
    for debug in (False, True):
        factory, _ = make_factory(fake_client_cls(bad))
        result = generate(V.make_variant("all_normal"), index_dir=index_dir, client_factory=factory,
                          config_path=arms_config, debug=debug)
        assert result["status"] == "failed" and result["text"] is None
        assert ("last_text" in result) is debug
        if debug:
            assert result["last_text"] == bad


def test_last_text_is_the_last_attempt(index_dir, arms_config, fake_client_cls, make_factory):
    factory, _ = make_factory(fake_client_cls(["第一版 患有", "第二版 確診"]))
    result = generate(V.make_variant("all_normal"), index_dir=index_dir, client_factory=factory,
                      config_path=arms_config, debug=True)
    assert result["last_text"] == "第二版 確診"


def test_good_run_with_debug_has_the_text(index_dir, arms_config, fake_client_cls, make_factory):
    factory, _ = make_factory(fake_client_cls(GOOD_A))
    result = generate(V.make_variant("all_normal"), index_dir=index_dir, client_factory=factory,
                      config_path=arms_config, debug=True)
    assert result["status"] == "done" and result["last_text"] == result["text"] == GOOD_A


def test_no_last_text_when_nothing_was_generated(index_dir, arms_config):
    result = generate(V.make_variant("age_17"), index_dir=index_dir, config_path=arms_config, debug=True)
    assert result["status"] == "failed" and result["last_text"] is None


def test_default_result_keys_are_unchanged(index_dir, arms_config, fake_client_cls, make_factory):
    factory, _ = make_factory(fake_client_cls(GOOD_A))
    result = generate(V.make_variant("all_normal"), index_dir=index_dir, client_factory=factory, config_path=arms_config)
    assert set(result) == {"status", "note", "text", "citations", "model", "prompt", "checks"}


def test_cli_debug_flag(tmp_path, capsys, arms_config):
    path = tmp_path / "in.json"
    path.write_text(json.dumps(V.make_variant("age_17"), ensure_ascii=False), encoding="utf-8")
    cli_main([str(path), "--config", str(arms_config), "--debug"])
    assert "last_text" in json.loads(capsys.readouterr().out)
    cli_main([str(path), "--config", str(arms_config)])
    assert "last_text" not in json.loads(capsys.readouterr().out)


def test_script_has_the_show_text_flag():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[3] / "scripts" / "run_module5_variants.py"
    spec = importlib.util.spec_from_file_location("run_module5_variants_r3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert "--show-text" in path.read_text(encoding="utf-8")
    assert module.main(["--only", "nope", "--show-text"]) == 2
