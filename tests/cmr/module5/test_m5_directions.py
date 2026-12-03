"""Direction words next to 正常範圍 / 低於…, real model texts, and correct vs flipped texts for every variant."""
from __future__ import annotations

from pathlib import Path
import re

import pytest

import variants as V
from cmr.module5.check import check_contradiction, check_status_unchanged, failed_rules, run_checks
from cmr.module5.inputs import DeidFailure, prepare_input
from cmr.module5.prompt import FIXED_SCOPE_SENTENCE, blocked_sentence

TEXTS = Path(__file__).parent / "fixtures" / "real_model_texts_arm_d.txt"
PASSAGES = ["background text of a guideline"] * 4


def real_texts() -> dict[str, str]:
    raw = TEXTS.read_text(encoding="utf-8").split("\nSUMMARY")[0]  # the table and the summary line are not texts
    parts = re.split(r"^--- (\w+) ---\n", raw, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2) if parts[i + 1].strip()}


REAL = real_texts()


# Stored texts of variants that left the real-run list (LVEF blocked is a defensive case since 2026-12-04).
_RETIRED = {"blocked_lvef_only": dict(blocked={"lvef": V.QC_REASON})}


def clean_of(name):
    data = V.build_variant(**_RETIRED[name]) if name in _RETIRED else V.make_variant(name)
    return prepare_input(data)[0]


# --- the false positive: "低於正常範圍" is a low claim, not a normal claim -----------------------------------

def test_the_low_lvef_28_text_of_the_real_model_passes():
    clean = clean_of("low_lvef_28")
    results = run_checks(REAL["low_lvef_28"], clean, n_citations=4, passages=None)
    assert failed_rules(results) == [], results


@pytest.mark.parametrize(
    "sentence",
    [
        "由於 LVEF 低於正常範圍，建議評估原因 [1]。",
        "LVEF 低於正常值。",
        "LVEF 低於正常下限。",
        "LVEF 28.0%，低於正常區間。",
        "LVEF 偏低，未達正常範圍 [1]。",
        "LVESV 高於正常範圍上限。".replace("LVESV", "LVEF 偏低；LVESV"),
    ],
)
def test_normal_range_is_not_a_verdict_normal(sentence):
    data = clean_of("low_lvef_28")
    assert check_status_unchanged(sentence, data)["ok"], sentence
    assert check_contradiction(sentence, data)["ok"], sentence


@pytest.mark.parametrize(
    "sentence",
    [
        "LVEF 在正常範圍內。",
        "LVEF 落在正常範圍之內。",
        "LVEF 正常。",
        "LVEF 28.0%，在正常範圍中。".replace("中", "內"),
        "LVEF 高於正常範圍。",
    ],
)
def test_a_real_verdict_still_fails_for_a_low_metric(sentence):
    data = clean_of("low_lvef_28")
    assert not check_status_unchanged(sentence, data)["ok"], sentence


def test_normal_range_phrases_for_a_normal_metric():
    data = clean_of("all_normal")
    assert check_status_unchanged("LVEF 在正常範圍內。", data)["ok"]
    assert not check_status_unchanged("LVEF 低於正常範圍。", data)["ok"]
    assert not check_status_unchanged("LVEF 高於正常範圍。", data)["ok"]
    assert check_status_unchanged("LVEF 為 60.0%（正常範圍 51–76%），在正常範圍內。", data)["ok"]


# --- the 17 texts of the real model ------------------------------------------------------------------------------

@pytest.mark.parametrize("name", [n for n in REAL if n not in ("variant",)])
def test_real_model_texts_pass_the_direction_rules(name):
    try:
        clean = clean_of(name)
    except DeidFailure:
        pytest.skip("input refused")
    # The real passages are not stored, so a guideline number with a [n] marker passes on the marker alone.
    results = run_checks(REAL[name], clean, n_citations=4, passages=None)
    assert failed_rules(results) == [], (name, [r for r in results if not r["ok"]])


# --- a correct and a flipped text for every variant ----------------------------------------------------------------

_WORD = {"normal": "在參考範圍內", "high": "高於參考範圍", "low": "低於參考範圍"}
_FLIP = {"normal": "高於參考範圍", "high": "低於參考範圍", "low": "在參考範圍內"}


def metric_sentence(m, word):
    unit = m["unit"]
    return (
        f"{m['label']} 為 {m['value']} {unit}（參考範圍 {m['ref_low']}–{m['ref_high']} {unit}），{word}。"
    )


def build_text(clean, flip_key=None):
    sentences = []
    for m in clean["metrics"]:
        word = _FLIP[m["status"]] if m["key"] == flip_key else _WORD[m["status"]]
        sentences.append(metric_sentence(m, word))
    labels = "、".join(a["label"] for a in clean["abnormal_findings"])
    para1 = "針對本次檢查，" + "".join(sentences)
    if labels:
        para1 += f"系統標記的異常發現為{labels}。"
    candidate = clean["research_candidate"].get("top_candidate_zh")
    if candidate:
        para1 += f"研究候選為「{candidate}」（非診斷）。"
    rest = blocked_sentence(clean["blocked_keys"]) or ""
    return (
        f"結論\n{para1}\n建議的後續檢查方向\n依指引，由醫師判斷後續檢查方向 [1]。\n"
        f"說明（未評估項目與限制）\n{FIXED_SCOPE_SENTENCE}{rest}本結果為研究用原型系統，非診斷，請醫師複核。"
    )


VARIANTS = [n for n in V.variant_names() if V.expectation(n) != "fail_input"]


@pytest.mark.parametrize("name", VARIANTS)
def test_correct_text_passes_every_rule(name):
    clean = clean_of(name)
    results = run_checks(build_text(clean), clean, n_citations=4, passages=PASSAGES)
    assert failed_rules(results) == [], (name, [r for r in results if not r["ok"]])


@pytest.mark.parametrize("name", VARIANTS)
def test_text_with_one_flipped_direction_fails(name):
    clean = clean_of(name)
    abnormal = [m for m in clean["metrics"] if m["status"] != "normal"]
    for target in (abnormal[0] if abnormal else clean["metrics"][0], clean["metrics"][0]):
        text = build_text(clean, flip_key=target["key"])
        failed = failed_rules(run_checks(text, clean, n_citations=4, passages=PASSAGES))
        assert "status_unchanged" in failed, (name, target["key"])


def test_the_age_17_variant_is_not_checked():
    with pytest.raises(DeidFailure):
        prepare_input(V.make_variant("age_17"))
