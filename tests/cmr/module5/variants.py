"""Synthetic module5_input variants for the module 5 tests and for scripts/run_module5_variants.py.

All variants start from fixture A (synthetic numbers, no clinical meaning). Each one is internally consistent:
the values come from the volumes (SV = EDV - ESV, EF = SV / EDV, indices = value / BSA, CO = SV * HR), the status
and mark come from the reference range, and the findings, abnormal findings, system conclusion, research candidate
and retrieval query follow from the status. Reference ranges of the female variant are synthetic too.
Names and the system conclusion follow spec revisions 5 and 6 (2026-12-03).
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

FIXTURE_A = Path(__file__).parent / "fixtures" / "a_all_normal.json"

# key: (label, unit, source table) in the order of the spec
_META = {
    "lv_edv": ("左心室舒張末期容積 LVEDV", "mL", 5), "lv_edvi": ("LVEDV 指數 LVEDVI", "mL/m²", 5),
    "lv_esv": ("左心室收縮末期容積 LVESV", "mL", 5), "lv_esvi": ("LVESV 指數 LVESVI", "mL/m²", 5),
    "lv_sv": ("左心室每搏輸出量 LVSV", "mL", 5), "lv_svi": ("LVSV 指數 LVSVI", "mL/m²", 5),
    "lvef": ("左心室射出分率 LVEF", "%", 5), "co": ("左心室心輸出量 LVCO", "L/min", 5),
    "ci": ("心臟指數 LVCI", "L/min/m²", 5), "myocardial_mass": ("左心室心肌質量 LVM", "g", 5),
    "mass_index": ("LVM 指數 LVMI", "g/m²", 5),
    "rv_edv": ("右心室舒張末期容積 RVEDV", "mL", 10), "rv_edvi": ("RVEDV 指數 RVEDVI", "mL/m²", 10),
    "rv_esv": ("右心室收縮末期容積 RVESV", "mL", 10), "rv_esvi": ("RVESV 指數 RVESVI", "mL/m²", 10),
    "rv_sv": ("右心室每搏輸出量 RVSV", "mL", 10), "rv_svi": ("RVSV 指數 RVSVI", "mL/m²", 10),
    "rvef": ("右心室射出分率 RVEF", "%", 10),
}
_RANGES_M = {
    "lv_edv": (83, 207), "lv_edvi": (47, 107), "lv_esv": (19, 88), "lv_esvi": (11, 47), "lv_sv": (55, 127),
    "lv_svi": (30, 66), "lvef": (51, 76), "co": (3.9, 8.3), "ci": (2.1, 4.3), "myocardial_mass": (57, 152),
    "mass_index": (36, 75), "rv_edv": (87, 244), "rv_edvi": (53, 123), "rv_esv": (29, 117), "rv_esvi": (17, 59),
    "rv_sv": (43, 146), "rv_svi": (28, 75), "rvef": (42, 72),
}
# Synthetic female ranges (about 85 percent of the male range). They only show a different ref_sex.
_RANGES_F = {k: (round(lo * 0.85, 1), round(hi * 0.85, 1)) for k, (lo, hi) in _RANGES_M.items()}
# Names of spec revision 5: Chinese name plus the English code.
_CANDIDATES = {
    "NOR": "正常（NOR）", "MINF": "心肌梗塞（MINF）", "DCM": "擴張型心肌病變（DCM）", "HCM": "肥厚型心肌病變（HCM）",
    "RV": "右心室異常（RV）",
}
# Metrics that the system conclusion lists only when they are high or low (spec revision 6).
_CONCLUSION_OPTIONAL = {"lv_edv": "左心室舒張末期容積", "lv_esv": "左心室收縮末期容積", "myocardial_mass": "左心室心肌質量"}
QC_REASON = "分割品質檢查未通過，不判讀"
RV_QC_DETAIL = "右心室收縮末期容積大於或等於舒張末期容積（ED／ES 可能顛倒或分割錯誤）"
# Classification lines without a research candidate (team answer 2026-12-04).
_CLASSIFICATION_LINES = {
    "insufficient_data": "疾病分類：資料不足（無法分類）。",
    "out_of_scope": "疾病分類：超出範圍（無法分類）。",
    "failed": "疾病分類：未產生研究候選（原因見審閱頁的分析狀態）。",
}
_CLASSIFICATION_LABELS = {"insufficient_data": "資料不足（無法分類）", "out_of_scope": "超出範圍（無法分類）", "failed": "未產生研究候選"}
_FINDING_LABELS = {
    "LV_DILATION": "左心室擴大", "LV_SYS_DYSFUNCTION": "左心室收縮功能下降", "RV_DILATION": "右心室擴大",
    "RV_SYS_DYSFUNCTION": "右心室收縮功能下降", "MYO_HYPERTROPHY": "心肌質量增加", "LOW_CARDIAC_OUTPUT": "心輸出量偏低",
}
_RULES = {
    "LV_DILATION": ("lv_edv", "lv_edvi", "high"), "LV_SYS_DYSFUNCTION": ("lvef", None, "low"),
    "RV_DILATION": ("rv_edv", "rv_edvi", "high"), "RV_SYS_DYSFUNCTION": ("rvef", None, "low"),
    "MYO_HYPERTROPHY": ("myocardial_mass", "mass_index", "high"), "LOW_CARDIAC_OUTPUT": ("co", "ci", "low"),
}
_NO_BSA_KEYS = {"lv_edvi", "lv_esvi", "lv_svi", "mass_index", "rv_edvi", "rv_esvi", "rv_svi", "ci"}


def _status(value: float, low: float, high: float) -> tuple[str, str]:
    if value < low:
        return "low", "↓ 偏低"
    if value > high:
        return "high", "↑ 偏高"
    return "normal", "正常"


def build_variant(
    *,
    lv_edv: float = 150.0,
    lv_esv: float = 60.0,
    mass: float = 120.0,
    rv_edv: float = 160.0,
    rv_esv: float = 75.0,
    bsa: float | None = 1.841,
    hr: float | None = 70.0,
    sex: str = "男",
    age: int = 40,
    indication: str | None = "胸痛評估",
    history: str | None = "高血壓、糖尿病",
    blocked: dict[str, str] | None = None,
    candidate: str | None = "NOR",
    regional_max_mm: float | None = None,
    needs_review: bool = False,
    classification: str | None = None,
    qc_warning: str | None = None,
) -> dict[str, Any]:
    """Build one consistent module5_input from the volumes. `blocked` maps a metric key to its reason.

    The research candidate follows the real model (team answer 2026-12-04): decision_status "review_required",
    label 需人工審閱（研究候選：X）, and a 候選排序 line after the 疾病分類 line. needs_review=True gives the test value
    of spec example A ("needs_review", no 候選排序 line). classification ("insufficient_data", "out_of_scope",
    "failed") gives a state without a candidate. qc_warning adds the line 分割品質檢查有警示（…）。
    """
    base = json.loads(FIXTURE_A.read_text(encoding="utf-8"))
    ranges = _RANGES_M if sex == "男" else _RANGES_F
    blocked = dict(blocked or {})
    values: dict[str, float] = {}
    for side, edv, esv in (("lv", lv_edv, lv_esv), ("rv", rv_edv, rv_esv)):
        sv = edv - esv
        values.update({f"{side}_edv": edv, f"{side}_esv": esv, f"{side}_sv": sv, f"{side}ef": 100.0 * sv / edv})
    values["myocardial_mass"] = mass
    if hr is not None:
        values["co"] = values["lv_sv"] * hr / 1000.0
    if bsa is not None:
        for key in ("lv_edv", "lv_esv", "lv_sv", "rv_edv", "rv_esv", "rv_sv"):
            values[key + "i"] = values[key] / bsa
        values["mass_index"] = mass / bsa
        if hr is not None:
            values["ci"] = values["co"] / bsa
    if bsa is None:
        for key in _NO_BSA_KEYS:
            blocked.setdefault(key, "無法計算")
    if hr is None:
        for key in ("co", "ci"):
            blocked.setdefault(key, "無法計算")

    metrics: list[dict[str, Any]] = []
    for key, (label, unit, table) in _META.items():
        if key in blocked or key not in values:
            blocked.setdefault(key, "無法計算")
            continue
        lo, hi = ranges[key]
        digits = 2 if key == "ci" else 1
        value = round(values[key], digits)
        status, mark = _status(value, lo, hi)
        metrics.append(
            {"key": key, "label": label, "value": value, "unit": unit, "ref_low": lo, "ref_high": hi,
             "status": status, "mark": mark, "ref_sex": "M" if sex == "男" else "F", "source": f"KB2020 Table {table}"}
        )
    blocked_keys = [k for k in _META if k in blocked]
    by_key = {m["key"]: m for m in metrics}
    findings = [deepcopy(m) for m in metrics if m["status"] in ("high", "low")]
    codes = []
    for code, (k1, k2, want) in _RULES.items():
        if any(k in by_key and by_key[k]["status"] == want for k in (k1, k2) if k):
            codes.append(code)
    abnormal = [{"code": c, "label": _FINDING_LABELS[c]} for c in codes]

    ref = ["NOR", "MINF", "DCM", "HCM", "RV"]
    ranking = ([candidate] + [c for c in ref if c != candidate][:1]) if candidate else []
    zh = _CANDIDATES.get(candidate or "")
    if classification is not None:
        candidate, zh, ranking = None, None, []

    def word(m: dict[str, Any]) -> str:
        return {"normal": "正常", "high": "偏高", "low": "偏低"}[m["status"]]

    # System conclusion of spec revision 6 and the team answers of 2026-12-04. Metric lines have no final period.
    # Only absolute values: LVEF always (when not blocked), LVEDV, LVESV and LVM only when high or low.
    metric_lines: list[str] = []
    if "lvef" in by_key:
        m = by_key["lvef"]
        metric_lines.append(f"左心室射出分率 {m['value']}%（參考 {m['ref_low']}–{m['ref_high']}%，{word(m)}）")
    for key, zh_name in _CONCLUSION_OPTIONAL.items():
        m = by_key.get(key)
        if m is not None and m["status"] in ("high", "low"):
            u = m["unit"]
            metric_lines.append(f"{zh_name} {m['value']} {u}（參考 {m['ref_low']}–{m['ref_high']} {u}，{word(m)}）")
    if metric_lines:
        lines = [f"定量結果（參考範圍：Kawel-Boehm 2020，依輸入性別：{sex}）：", *metric_lines]
    else:
        lines = ["定量結果：無可用之定量結果。"]
    if abnormal:
        lines.append("系統標記之異常發現：" + "、".join(a["label"] for a in abnormal) + "。")
    if all(k in blocked for k in _META if k.startswith("rv")):
        lines.append(f"分割品質檢查未通過（{RV_QC_DETAIL}），故相關指標不予判讀。")
    if qc_warning:
        lines.append(f"分割品質檢查有警示（{qc_warning}）。")
    if classification is not None:
        lines.append(_CLASSIFICATION_LINES[classification])
    elif not zh:
        lines.append(_CLASSIFICATION_LINES["failed"])
    else:
        lines.append(f"疾病分類：需人工審閱（研究候選：{zh}）。")
        if not needs_review:  # the real model adds the ranking; the needs_review test value of example A has none
            lines.append("候選排序：" + " > ".join(_CANDIDATES[c] for c in ranking) + "。")
    if indication:
        lines.append(f"檢查適應症：{indication}。")

    data = deepcopy(base)
    data["patient"] = {
        "age": age, "sex": sex, "height_cm": 175.0 if bsa else None, "weight_kg": 70.0 if bsa else None, "bsa": bsa,
        "indication": indication, "history": history, "bp": "120/80", "hr": hr,
    }
    data.update(
        blocked_keys=blocked_keys,
        blocked_reasons={k: blocked[k] for k in blocked_keys},
        metrics=metrics, findings=findings, abnormal_findings=abnormal, system_conclusion="\n".join(lines),
    )
    data["research_candidate"].update(
        label=f"需人工審閱（研究候選：{zh}）" if zh else _CLASSIFICATION_LABELS[classification or "failed"],
        decision_status=("needs_review" if needs_review else "review_required") if zh else classification,
        top_candidate=candidate, top_candidate_zh=zh,
        candidate_ranking=ranking, candidate_ranking_zh=[_CANDIDATES[c] for c in ranking],
        research_scores={c: round(0.6 - 0.4 * i, 1) for i, c in enumerate(ranking)},
    )
    if regional_max_mm is not None:
        data["regional"]["summary"]["wall_thickness_ed_max_mm"] = regional_max_mm
    age_text = f"{age} 歲{'男' if sex == '男' else '女'}性。"
    ind_text = f"檢查適應症：{indication}。" if indication else ""
    ef = f"LVEF {by_key['lvef']['value']}%" if "lvef" in by_key else "LVEF 未評估"
    abn = "、".join(a["label"] for a in abnormal) or "無"
    cand = f"疾病分類研究候選：{zh}（研究分數，非診斷）。" if zh else "疾病分類：未產生研究候選。"
    data["retrieval_query"] = (
        f"{age_text}{ind_text}研究用原型系統量測：{ef}（異常發現：{abn}）。{cand}"
        "請依 ESC／AHA 指引，整理與上述量測相關的指引內容及建議的後續檢查方向，供醫師參考；不作診斷。"
    )
    return data


_BLOCK_RV = {k: QC_REASON for k in _META if k.startswith("rv")}

# name -> (input builder kwargs, expectation). Expectation: "ok" (valid input), "masked" (valid after masking),
# "fail_input" (generate must return failed before any call).
SPECS: dict[str, tuple[dict[str, Any], str]] = {
    "all_normal": (dict(needs_review=True), "ok"),  # spec example A: test value needs_review
    "low_lvef_28": (dict(lv_edv=150.0, lv_esv=108.0, candidate="DCM"), "ok"),
    "mild_low_lvef_45": (dict(lv_edv=150.0, lv_esv=82.0, candidate="MINF"), "ok"),
    "lv_dilation": (dict(lv_edv=260.0, lv_esv=100.0, candidate="DCM"), "ok"),
    "high_lv_mass": (dict(mass=190.0, candidate="HCM"), "ok"),
    "rv_dilation": (dict(rv_edv=270.0, rv_esv=120.0, candidate="RV"), "ok"),
    "low_rvef": (dict(rv_edv=160.0, rv_esv=110.0, candidate="RV"), "ok"),
    "blocked_rv": (dict(blocked=_BLOCK_RV, candidate=None), "ok"),
    "no_height_weight": (dict(bsa=None, blocked={"co": "無法計算"}, candidate="NOR"), "ok"),
    "indication_and_history": (dict(indication="胸痛評估", history="高血壓、糖尿病", qc_warning="心尖切片的分割面積較小"), "ok"),
    "no_indication_no_history": (dict(indication=None, history=None), "ok"),
    "phone_and_name_in_indication": (dict(indication="胸痛評估 姓名：王小明 電話 0912-345-678"), "masked"),
    "age_17": (dict(age=17), "fail_input"),
    "candidate_null": (dict(candidate=None), "ok"),
    "hcm_candidate": (dict(mass=160.0, candidate="HCM", regional_max_mm=16.5), "ok"),
    "minf_candidate": (dict(lv_edv=150.0, lv_esv=85.0, candidate="MINF"), "ok"),
    "female_patient": (dict(sex="女", lv_edv=130.0, lv_esv=50.0, mass=100.0, rv_edv=140.0, rv_esv=65.0), "ok"),
}


def variant_names() -> list[str]:
    return list(SPECS)


def make_variant(name: str) -> dict[str, Any]:
    """Return the module5_input of one variant (a new dict each time)."""
    kwargs, _ = SPECS[name]
    return build_variant(**deepcopy(kwargs))


def expectation(name: str) -> str:
    return SPECS[name][1]


def all_variants() -> dict[str, dict[str, Any]]:
    return {name: make_variant(name) for name in SPECS}
