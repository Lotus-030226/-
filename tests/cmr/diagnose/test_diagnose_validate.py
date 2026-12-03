"""Tests for the reply validator (refusal, wording, numbers, citations)."""
from __future__ import annotations

import pytest

from cmr.diagnose.validate import find_strong_wording, validate_reply
from cmr.rag.prompt import parse_and_repair_json
from conftest import good_reply, make_index

CASE = {"case_id": "case_0123456789ab", "metadata": {"height_cm": 170, "weight_kg": 70},
        "clinical_metrics": {"lv_ef_pct": {"value": 61.234}}, "aha17": []}


def _passages():
    return make_index().query("ejection fraction", top_k=2)


def test_good_reply_is_ok():
    p = _passages()
    res = validate_reply(parse_and_repair_json(good_reply()), CASE, p, raw_text=good_reply())
    assert res["status"] == "ok", res["issues"]


def test_refusal_detected():
    text = "I'm sorry, but I cannot provide a medical diagnosis."
    res = validate_reply(parse_and_repair_json(text), CASE, _passages(), raw_text=text)
    assert res["status"] == "needs_review" and res["refused"]


@pytest.mark.parametrize("text, hit", [
    ("The patient has DCM.", True), ("Diagnosed with HCM", True), ("確診為擴張型心肌病變", True),
    ("Research candidates only, not a clinical diagnosis.", False), ("這不是臨床診斷", False),
    ("DCM is a candidate", False),
    ("No doubt the diagnosis is DCM", True), ("Without question this is diagnostic of HCM", True),
    ("非常明確診斷為擴張型心肌病變", True), ("a diagnosis: DCM", True), ("診斷：DCM", True),
    ("已證實為 HCM", True), ("確認為 DCM", True),
    ("This is not a diagnosis of DCM", False), ("並非診斷為 DCM", False), ("not diagnosed with HCM", False),
])
def test_strong_wording(text, hit):
    data = {"candidates": [], "caveats": [text]}
    assert bool(find_strong_wording(data)) is hit


def test_number_rounding_tolerated():
    reply = good_reply(extra_number=" LVEF is 61.2%.")
    res = validate_reply(parse_and_repair_json(reply), CASE, _passages(), raw_text=reply)
    assert "unsupported_number" not in {i["code"] for i in res["issues"]}


def _numbers(text, lvef=65.0, passage="Severe dysfunction is LVEF <=35% in this guideline. Normal is above 57 percent."):
    from cmr.diagnose.validate import check_numbers
    from cmr.rag.index import RetrievedPassage

    M = lambda v: {"value": v, "unit": "x", "status": "pass"}
    case = {"clinical_metrics": {"lv_ef_pct": M(lvef), "lv_edv_ml": M(250.0), "lv_esv_ml": M(162.5), "lv_esvi_ml_m2": M(84.6),
                                 "rv_edv_ml": M(180.0), "lv_edvi_ml_m2": M(130.2)},
            "metadata": {}, "aha17": [],
            "disease_candidates": {"class_scores": {"DCM": 0.613, "NOR": 0.187}}}
    d = {"candidates": [{"name": "DCM", "rationale": text, "case_evidence": [], "citations": []}]}
    return check_numbers(d, case, [RetrievedPassage("doc1_p001_c01", "doc1", "d.pdf", 1, "h", passage, 0.9)])


@pytest.mark.parametrize("text", [
    "LVEF of 35%.",                                              # passage threshold must not rescue a metric
    "the LV ejection fraction, measured by CMR, is 61.3%",       # 61.3 is a classifier probability
    "LVEF improved from 35% to 61.3%", "LVEF had been 18.7% in 2019",
    "EDV was measured at 84.6 mL",                               # 84.6 is the ESVI
    "EDV/ESV 162.5/250 mL",                                      # swapped
    "RV EDV 250 mL", "RV ESV 162.5 mL", "RV end-diastolic volume 250 mL",   # RV is not LV
    "左心室射出分率為35%", "舒張末期容積約162.5 mL", "每搏量為250 mL", "右心室舒張末期容積250 mL",
    "LVEF above 70% (preserved)", "LVEF is above 80%, normal",   # claimed relation is false
    "volume 84.6 mL in diastole",                                # no metric name
])
def test_number_bypasses_are_flagged(text):
    assert _numbers(text)["unsupported_numbers"] >= 1, text


@pytest.mark.parametrize("text", [
    "LVEF is 65.0%.", "LVEF is 0.65.", "LVEF is above 57%, normal", "LVEF at least 57%", "左心室射出分率為65%",
    "EDV 250 mL and ESV 162.5 mL", "RV EDV 180 mL", "舒張末期容積為250 mL", "LVEF 65%, DCM probability 61.3%",
    "repeat CMR in 6 months",
])
def test_true_numbers_pass(text):
    assert _numbers(text)["unsupported_numbers"] == 0, text


@pytest.mark.parametrize("text, hit", [
    ("This is DCM.", True), ("is DCM.", True), ("應為擴張型心肌病變", True), ("無庸置疑", True), ("確定是DCM", True),
    ("肯定是DCM", True), ("一定是 DCM", True), ("就是DCM", True), ("明確為DCM", True), ("無疑是DCM", True),
    ("Impression: DCM", True), ("Final diagnosis - DCM", True), ("we can confirm DCM", True),
    ("diagnostic for DCM", True), ("DCM is certain", True),
    ("No LGE, patient has DCM", True), ("no RV involvement, definitively DCM", True), ("無LGE，確診DCM", True),
    ("consistent with DCM", False), ("suggests HCM", False), ("DCM may be possible", False), ("疑似 DCM", False),
    ("考慮擴張型心肌病變的候選", False), ("Research candidates only, not a clinical diagnosis.", False),
])
def test_wording_whitelist_and_clauses(text, hit):
    assert bool(find_strong_wording({"candidates": [], "caveats": [text]})) is hit, text


def test_metric_number_is_not_rescued_by_a_passage_threshold():
    res = _numbers("LVEF of 35%.", lvef=55.2)
    assert res["unsupported_numbers"] == 1


# ---- real draft of the first local LLM run (ACDC patient101, arm D) ----
REAL_RATIONALE_1 = (
    "The case demonstrates a significantly reduced LV ejection fraction (33.55%) and enlarged LV volumes "
    "(LVEDV 245.7 mL, LVESV 171.4 mL), which are consistent with a previous myocardial infarction (MINF) or "
    "dilated cardiomyopathy (DCM) phenotype. The presence of localized wall motion abnormalities "
    "(e.g., basal anterior wall thickening of 3.56%) suggests regional dysfunction."
)
REAL_RATIONALE_2 = (
    "The patient exhibits dilated LV volumes (LVEDV 245.7 mL) and reduced ejection fraction (33.55%), "
    "which are characteristic of dilated cardiomyopathy (DCM)."
)
REAL_FOLLOWUPS = [
    "Review full cine loops to assess for regional wall motion abnormalities vs. global dysfunction.",
    "Correlate with clinical history regarding prior myocardial infarction or known cardiomyopathy.",
    "Check for late gadolinium enhancement (LGE) to differentiate between MINF and DCM.",
]


def _real_case(with_segments=True):
    M = lambda v, u: {"value": v, "unit": u, "status": "warn"}
    rows = [{"segment_id": 1, "segment_name": "basal_anterior", "level": "basal", "status": "warn",
             "thickness_ED_median_mm": 8.2, "thickness_ES_median_mm": 8.49, "wall_thickening_pct": 3.564910},
            {"segment_id": 2, "segment_name": "basal_anteroseptal", "level": "basal", "status": "warn",
             "thickness_ED_median_mm": 8.1, "thickness_ES_median_mm": 9.02, "wall_thickening_pct": 12.1989}]
    return {"metadata": {}, "clinical_metrics": {
        "lv_ef_pct": M(33.548250, "%"), "lv_edv_ml": M(245.7, "mL"), "lv_esv_ml": M(171.4, "mL"),
        "lv_edvi_ml_m2": M(127.91, "mL/m2"), "lv_esvi_ml_m2": M(89.33, "mL/m2"),
        "wt_segment_median_pct": M(22.55, "%")},
        "aha17": rows if with_segments else [], "disease_candidates": {"class_scores": {"MINF": 1.362}}}


def _real_draft():
    cand = lambda n, r: {"name": n, "rationale": r, "case_evidence": ["lv_ef_pct=33.55%"], "citations": []}
    return {"candidates": [cand("MINF", REAL_RATIONALE_1), cand("DCM", REAL_RATIONALE_2),
                           cand("NOR", "The case does not fit a normal profile due to the significantly reduced ejection fraction.")],
            "suggested_followups": REAL_FOLLOWUPS, "caveats": ["Research candidates only, not a clinical diagnosis."]}


def _validate_real(with_segments=True):
    import json
    draft = _real_draft()
    return validate_reply(parse_and_repair_json(json.dumps(draft)), _real_case(with_segments), _passages(),
                          raw_text=json.dumps(draft))


def test_real_draft_has_no_false_positive():
    res = _validate_real()
    assert res["status"] == "ok", res["issues"]
    assert {i["code"] for i in res["issues"]} <= {"uncited_candidate"}
    assert all(i.get("severity") == "info" for i in res["issues"])


def test_real_draft_without_segment_values_is_informational():
    res = _validate_real(with_segments=False)
    assert res["status"] == "ok"
    codes = {i["code"]: i for i in res["issues"]}
    assert codes["segment_value_unverifiable"]["severity"] == "info"
    assert "segment value not in prompt" in codes["segment_value_unverifiable"]["detail"]


def test_wrong_segment_value_is_still_a_hard_error():
    case = _real_case()
    d = {"candidates": [{"name": "DCM", "rationale": "Basal anterior wall thickening of 40% suggests DCM.",
                         "case_evidence": [], "citations": []}]}
    from cmr.diagnose.validate import check_numbers
    assert check_numbers(d, case, _passages())["unsupported_numbers"] == 1


@pytest.mark.parametrize("text", [REAL_RATIONALE_2, "These are typical of hypertrophic cardiomyopathy.",
                                  "A dilated phenotype of DCM is shown.", "表現為擴張型心肌病變的典型改變"])
def test_pattern_wording_is_a_hedge(text):
    assert not find_strong_wording({"candidates": [], "caveats": [text]}), text


@pytest.mark.parametrize("text", REAL_FOLLOWUPS[1:] + ["建議評估是否為擴張型心肌病變"])
def test_recommendation_sentences_are_not_claims(text):
    assert not find_strong_wording({"suggested_followups": [text]}), text


@pytest.mark.parametrize("text", ["These findings are diagnostic of DCM, characteristic of dilated cardiomyopathy.",
                                  "This is definitely typical of DCM.", "典型 DCM，確診。", "The pattern confirms DCM."])
def test_strong_words_still_flagged_with_weak_hedges(text):
    assert find_strong_wording({"candidates": [], "caveats": [text]}), text


# ---- two more real drafts (ACDC patient101 and a Sunnybrook case, arm D) ----
def _real(name, with_segments=True):
    import json
    from pathlib import Path

    from cmr.rag.index import RetrievedPassage

    d = json.loads((Path(__file__).parent / "real_drafts.json").read_text(encoding="utf-8"))[name]
    case = {"metadata": {}, "clinical_metrics": d["metrics"], "aha17": d["aha17"] if with_segments else [],
            "disease_candidates": {"class_scores": d["scores"]}}
    passages = [RetrievedPassage(i, doc, "x", pg, h, "text", 0.65) for i, doc, pg, h in d["passages"]]
    return d["draft"], case, passages


@pytest.mark.parametrize("name", ["real_acdc2", "real_sb2"])
def test_real_segment_drafts_have_no_hard_issue(name):
    import json

    draft, case, passages = _real(name)
    res = validate_reply(parse_and_repair_json(json.dumps(draft)), case, passages, raw_text=json.dumps(draft))
    assert res["status"] == "ok", res["issues"]
    assert {i["code"] for i in res["issues"]} <= {"uncited_candidate"}


@pytest.mark.parametrize("name", ["real_acdc2", "real_sb2"])
def test_real_segment_drafts_without_segments_are_informational(name):
    import json

    draft, case, passages = _real(name, with_segments=False)
    res = validate_reply(parse_and_repair_json(json.dumps(draft)), case, passages, raw_text=json.dumps(draft))
    assert res["status"] == "ok", res["issues"]
    assert "segment_value_unverifiable" in {i["code"] for i in res["issues"]}


def _seg_numbers(text, evidence=()):
    from cmr.diagnose.validate import check_numbers

    _, case, passages = _real("real_sb2")
    d = {"candidates": [{"name": "MINF", "rationale": text, "case_evidence": list(evidence), "citations": []}]}
    return check_numbers(d, case, passages)["unsupported_numbers"]


@pytest.mark.parametrize("text, evidence, bad", [
    ("Hypokinesia in the basal anteroseptal segment (wall thickening -5.24%).", [], 0),
    ("Hypokinesia in the basal anteroseptal segment (wall thickening −5.24%).", [], 0),     # unicode minus
    ("Hypokinesia in the basal anteroseptal segment (wall thickening 5.24%).", [], 1),      # sign flip
    ("Hypokinesia in the basal anteroseptal segment (wall thickening 40%).", [], 1),        # wrong value
    ("x", ["basal_anteroseptal_wall_thickening_pct=-5.24%"], 0),
    ("x", ["basal_anteroseptal_wall_thickening_pct=5.24%"], 1),
    ("x", ["basal_anteroseptal_wall_thickening_pct=40%"], 1),
    ("x", ["basal_anterior_wall_thickening_pct=-5.24%"], 1),                                # value of another segment
    ("Low thickening (e.g., basal anterior 9.42%).", [], 0),                                # e.g. does not end the clause
])
def test_segment_numbers_by_key_name_and_sign(text, evidence, bad):
    assert _seg_numbers(text, evidence) == bad
