

"""Structured CMR report (SCMR 2022 layout) of the web app. Research use only.

The report has five sections: 一 exam information, 二 exam method, 三 findings (3.1 LV, 3.2 RV, 3.3 AHA 17 segments,
3.4 pipeline figures), 四 conclusion (4.1 module 5 text, 4.2 system summary), 五 disclaimer and sign-off.
Reference ranges: Kawel-Boehm 2020 (KB2020) by sex. Segment model: AHA 17 segments (Cerqueira 2002).

Inputs (dicts): classification, metrics, patient. compose.py builds them from the pipeline outputs.
The report shows identity fields (MRN, name, birth date) in section 一 only. build_module5_input() never copies them.
Outputs: report.md, report.html, report.json and, when a renderer is available, report.pdf.
"""
from __future__ import annotations

import base64
import html as _html
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from datetime import datetime

from cmr.module5.prompt import DEFAULT_LIMITATIONS


SHOW_DERIVED_METRICS = True
SHOW_META_LINE       = False
SHOW_TABLE_HINT      = True
SHOW_REGIONAL        = True
SHOW_EF_SEVERITY     = False


SHOW_NOT_ASSESSED    = False


SHOW_THICKNESS_VERDICT = False
THICKNESS_VERDICT_OFF_NOTE = ("節段壁厚僅列數值與參考範圍（KB2020 Table 26）；本系統的壁厚量法與該參考範圍來源研究的量法"
                              "之可比性尚未驗證，故不作高於／低於判定。")


AGE_MIN = 18
AGE_MIN_MESSAGE = "本系統限 18 歲以上成人使用（依民法第 12 條成年年齡），未滿 18 歲不產生報告。"


PAPILLARY_CONVENTION = "blood_pool"


PAPILLARY_CONFIRMED  = True


FORCE_DEMO_FLAG     = False
DEMO_FIELDS_DEFAULT = {"height_cm", "weight_kg", "bsa_m2", "hr"}

REPORT_VERSION = "CMR report 1.0"


REFERENCE_RANGES = {

    "lv_edv":          {"M": (83, 207),  "F": (70, 155),  "unit": "mL",       "label": "左心室舒張末期容積 LVEDV",   "src": "KB2020 Table 5", "depends": []},
    "lv_edvi":         {"M": (47, 107),  "F": (45, 93),   "unit": "mL/m²",    "label": "LVEDV 指數 LVEDVI",          "src": "KB2020 Table 5", "depends": ["bsa"]},
    "lv_esv":          {"M": (19, 88),   "F": (15, 64),   "unit": "mL",       "label": "左心室收縮末期容積 LVESV",   "src": "KB2020 Table 5", "depends": []},
    "lv_esvi":         {"M": (11, 47),   "F": (10, 38),   "unit": "mL/m²",    "label": "LVESV 指數 LVESVI",          "src": "KB2020 Table 5", "depends": ["bsa"]},
    "lv_sv":           {"M": (55, 127),  "F": (47, 99),   "unit": "mL",       "label": "左心室每搏輸出量 LVSV",      "src": "KB2020 Table 5", "depends": []},

    "lv_svi":          {"M": (30, 66),   "F": (30, 59),   "unit": "mL/m²",    "label": "LVSV 指數 LVSVI",            "src": "KB2020 Table 5", "depends": ["bsa"]},
    "lvef":            {"M": (51, 76),   "F": (52, 79),   "unit": "%",        "label": "左心室射出分率 LVEF",        "src": "KB2020 Table 5", "depends": []},

    "co":              {"M": (3.9, 8.3), "F": (3.0, 6.9), "unit": "L/min",    "label": "左心室心輸出量 LVCO",        "src": "KB2020 Table 5", "depends": ["hr"]},
    "ci":              {"M": (2.1, 4.3), "F": (1.9, 4.0), "unit": "L/min/m²", "label": "心臟指數 LVCI",              "src": "KB2020 Table 5", "depends": ["hr", "bsa"]},
    "myocardial_mass": {"M": (57, 152),  "F": (43, 103),  "unit": "g",        "label": "左心室心肌質量 LVM",         "src": "KB2020 Table 5", "depends": []},
    "mass_index":      {"M": (36, 75),   "F": (30, 59),   "unit": "g/m²",     "label": "LVM 指數 LVMI",              "src": "KB2020 Table 5", "depends": ["bsa"]},

    "rv_edv":          {"M": (87, 244),  "F": (68, 176),  "unit": "mL",       "label": "右心室舒張末期容積 RVEDV",   "src": "KB2020 Table 10", "depends": []},
    "rv_edvi":         {"M": (53, 123),  "F": (48, 104),  "unit": "mL/m²",    "label": "RVEDV 指數 RVEDVI",          "src": "KB2020 Table 10", "depends": ["bsa"]},
    "rv_esv":          {"M": (29, 117),  "F": (20, 80),   "unit": "mL",       "label": "右心室收縮末期容積 RVESV",   "src": "KB2020 Table 10", "depends": []},
    "rv_esvi":         {"M": (17, 59),   "F": (13, 48),   "unit": "mL/m²",    "label": "RVESV 指數 RVESVI",          "src": "KB2020 Table 10", "depends": ["bsa"]},
    "rvef":            {"M": (42, 72),   "F": (46, 74),   "unit": "%",        "label": "右心室射出分率 RVEF",        "src": "KB2020 Table 10", "depends": []},
    "rv_sv":           {"M": (43, 146),  "F": (39, 109),  "unit": "mL",       "label": "右心室每搏輸出量 RVSV",      "src": "KB2020 Table 10", "depends": []},
    "rv_svi":          {"M": (28, 75),   "F": (29, 66),   "unit": "mL/m²",    "label": "RVSV 指數 RVSVI",            "src": "KB2020 Table 10", "depends": ["bsa"]},
}

LV_KEYS = ["lv_edv", "lv_edvi", "lv_esv", "lv_esvi", "lv_sv", "lv_svi", "lvef", "co", "ci", "myocardial_mass", "mass_index"]
RV_KEYS = ["rv_edv", "rv_edvi", "rv_esv", "rv_esvi", "rv_sv", "rv_svi", "rvef"]
DERIVED_KEYS = {"lv_edvi", "lv_esvi", "lv_sv", "co", "ci", "mass_index", "rv_edvi", "rv_esvi", "rvef", "lv_svi", "rv_sv", "rv_svi"}


SEGMENT_THICKNESS_REF = {

    1: (5, 10, 4, 9),   2: (6, 12, 5, 10),  3: (6, 11, 5, 9),   4: (6, 10, 4, 8),
    5: (5, 10, 4, 9),   6: (5, 10, 4, 8),   7: (4, 9, 4, 8),    8: (5, 10, 4, 8),
    9: (6, 10, 5, 9),  10: (5, 9, 4, 8),   11: (4, 9, 3, 7),   12: (4, 9, 4, 8),
   13: (4, 9, 3, 9),   14: (4, 9, 4, 8),   15: (4, 8, 3, 7),   16: (4, 8, 4, 8),
}

SEGMENT_NAME_ZH = {
    "basal_anterior": "基底前壁", "basal_anteroseptal": "基底前中隔", "basal_inferoseptal": "基底下中隔",
    "basal_inferior": "基底下壁", "basal_inferolateral": "基底下側壁", "basal_anterolateral": "基底前側壁",
    "mid_anterior": "中段前壁", "mid_anteroseptal": "中段前中隔", "mid_inferoseptal": "中段下中隔",
    "mid_inferior": "中段下壁", "mid_inferolateral": "中段下側壁", "mid_anterolateral": "中段前側壁",
    "apical_anterior": "心尖前壁", "apical_septal": "心尖中隔", "apical_inferior": "心尖下壁",
    "apical_lateral": "心尖側壁", "apical_cap": "心尖頂",
}


WALL_MOTION_TERMS = ("normal", "hyperkinetic", "hypokinetic", "akinetic", "dyskinetic",
                     "dyssynchronous", "not evaluable due to artifact", "not assessed")
WALL_THICKNESS_TERMS = ("thin", "hypertrophied", "normal")
HYPERTROPHY_PATTERNS = ("concentric", "eccentric", "asymmetric")
ANEURYSM_TERMS = ("true", "false")
SEPTAL_CURVATURE_TERMS = ("normal (right convex)", "flat", "bowing into LV")

LGE_DISTRIBUTION = ("subepicardial", "intramural", "subendocardial", "transmural")
LGE_TRANSMURALITY = ("≤25%", "26–50%", "51–75%", "76–100%")
LGE_PATTERN = ("focal", "multifocal", "diffuse")
LGE_INTERPRETATION = ("ischemic injury", "nonischemic injury or infiltration")


PENDING = "尚未判定"


FINDING_BASIS_NOTE = "異常發現依絕對值判定；體表面積指數化值的判定見上表。"

TABLE_HINT_LINES = (
    "參考範圍：成人、依生理性別區分之 mean ± 2SD（Kawel-Boehm 2020）。",
    "「↑ 偏高／↓ 偏低」表示數值超出參考範圍。",
)


def _table_note_lines(ctx, section):
    lines = list(TABLE_HINT_LINES) if SHOW_TABLE_HINT else []
    lines.append(FINDING_BASIS_NOTE)
    lines += (ctx.get("missing_notes") or {}).get(section, [])
    return lines

REGIONAL_NA_TEXT = "17 節段無法計算（原因見審閱頁的分析狀態）。"


NO_HR_NOTE = "未提供心率，未計算心輸出量（CO）與心臟指數（CI）。"
NO_BSA_NOTE_LV = "未提供身高或體重，未計算體表面積及指數化數值（含心臟指數）。"
NO_BSA_NOTE_RV = "未提供身高或體重，未計算體表面積及指數化數值。"

FINDING_RULES = [
    ("LV_DILATION",        "左心室擴大",         lambda d: d.get("lv_edv_status") == "high"),
    ("LV_SYS_DYSFUNCTION", "左心室收縮功能下降", lambda d: d.get("lvef_status") == "low"),
    ("RV_DILATION",        "右心室擴大",         lambda d: d.get("rv_edv_status") == "high"),
    ("RV_SYS_DYSFUNCTION", "右心室收縮功能下降", lambda d: d.get("rvef_status") == "low"),
    ("MYO_HYPERTROPHY",    "心肌質量增加",       lambda d: d.get("myocardial_mass_status") == "high"),
    ("LOW_CARDIAC_OUTPUT", "心輸出量偏低",       lambda d: d.get("co_status") == "low"),
]


NOT_ACQUIRED = [
    ("II.D", "延遲釓劑增強（LGE）", "本次檢查未執行延遲釓劑增強（LGE）序列，故未評估心肌纖維化或疤痕。"),
    ("II.H", "組織特徵（T1 / T2 / T2* / ECV）", "本次檢查未執行 T1 / T2 / T2* mapping，故未評估心肌組織特徵（水腫、鐵沉積、瀰漫性纖維化）。"),
    ("II.E", "血管擴張劑壓力灌流", "本次檢查未執行灌流序列，故未評估心肌缺血。"),
    ("II.F", "壓力功能（dobutamine / 運動）", "本次檢查未執行壓力測試，故未評估可誘發之壁運動異常。"),
    ("II.G", "血流定量（phase contrast）", "本次檢查未執行速度編碼序列，故未評估血流、瓣膜逆流或壓力差。"),
    ("II.J–M", "心房、心包膜、腫塊與血栓、血管造影", "本系統未分析上述結構。"),
]
NOT_IMPLEMENTED = [

    ("II.B", "右心室結構與功能", "本次沒有取得右心室容積（沒有分割遮罩，或遮罩中沒有右心室），故 RVEDV / RVESV / RVEF 及其指數化值未評估。"),
    ("II.B.3", "室間隔曲度", "尚未實作。"),
    ("II.A.2.i", "區域壁運動用詞", "已列出各節段增厚率，但增厚率轉換為 SCMR 用詞的閾值尚未定義，故用詞欄暫不判定。"),
    ("II.A.1.v", "壁厚分類與肥厚型態", "thin / hypertrophied / normal 之判準尚未定義，故暫不判定。"),
    ("II.A.2.iii", "心室瘤", "尚未實作。"),
    ("II.I", "應變（strain）", "本系統未分析（SCMR 列為可選）。"),
]

DISCLAIMER = "本報告由研究用原型系統自動產生，僅供學術研究與教學展示，非醫療器材，不得用於臨床診斷或治療決策。"

M5_DISCLAIMER = "由大型語言模型依指引產生之草稿，非診斷，請醫師複核"
M5_NOT_MADE = "結論與建議（大型語言模型）未產生："

# Pipeline figures in report order. The report embeds the files that the pipeline wrote; it draws no image itself.
FIGURE_ORDER = (
    ("aha17", "AHA 17 節段靶心圖"),
    ("montage_ed_es", "ED／ES 各切片分割疊圖"),
    ("mask_overlay", "代表切片分割疊圖"),
    ("volume_curve", "心室容積曲線"),
)
FIGURE_NOTE = "影像與疊圖由分析流程直接產生，未經人工修改；分割為模型預測，請醫師複核。"


def _cite_text(c):
    if isinstance(c, str):
        return c
    if isinstance(c, dict) and c.get("source"):
        parts = [str(c["source"])]
        if c.get("section"):
            parts.append(str(c["section"]))
        if c.get("page"):
            parts.append(f"p. {c['page']}")
        return "，".join(parts)
    return json.dumps(c, ensure_ascii=False)


def _m5_citations(m5o):
    cites = m5o.get("citations")
    if not isinstance(cites, list):
        return []
    return [_cite_text(c) for c in cites]


def _load(src):
    if isinstance(src, str):
        with open(src, "r", encoding="utf-8") as f:
            return json.load(f)
    return src if isinstance(src, dict) else {}


def g(d, key, default="N/A"):
    if not isinstance(d, dict):
        return default
    v = d.get(key, default)
    return default if v in (None, "") else v


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _round(x, n=1):
    return None if x is None else round(x, n)


def _sex_key(patient):
    s = str(g(patient, "sex", "")).strip()
    return "F" if s in ("女", "F", "Female", "female") else "M"


def _vocab(term, allowed):
    if term not in allowed and term != PENDING:
        raise ValueError(f"「{term}」不在 SCMR 受控詞彙清單內：{allowed}")
    return term


def _fmt(v, n=None):
    if v is None:
        return "—"
    if n is not None and isinstance(v, (int, float)):
        return f"{v:.{n}f}"
    if isinstance(v, float) and v.is_integer():
        return f"{v:.1f}"
    return str(v)


def _demo_fields(patient):
    fields = set()
    meta = patient.get("_meta") if isinstance(patient, dict) else None
    if isinstance(meta, dict):
        fields |= set(meta.get("demo_fields") or [])
    if FORCE_DEMO_FLAG:
        fields |= DEMO_FIELDS_DEFAULT
    return fields


def derive_metrics(metrics, patient):
    out = dict(metrics)
    lv_edv, lv_esv = _num(metrics.get("lv_edv")), _num(metrics.get("lv_esv"))
    rv_edv, rv_esv = _num(metrics.get("rv_edv")), _num(metrics.get("rv_esv"))
    mass = _num(metrics.get("myocardial_mass"))
    hr = _num(g(patient, "hr", None))


    bsa = _num(patient.get("bsa_m2") or patient.get("bsa"))
    if bsa is None:
        h = _num(patient.get("height_cm") or patient.get("height"))
        w = _num(patient.get("weight_kg") or patient.get("weight"))
        if h and w:
            bsa = (h * w / 3600.0) ** 0.5
    out["bsa"] = _round(bsa, 3)

    if lv_edv is not None and lv_esv is not None and lv_edv > 0:
        out["lv_sv"] = _round(lv_edv - lv_esv)
        out["lvef"] = _round(_num(metrics.get("ef")) if metrics.get("ef") is not None
                             else (lv_edv - lv_esv) / lv_edv * 100)
    if rv_edv is not None and rv_esv is not None and rv_edv > 0:
        out["rv_sv"] = _round(rv_edv - rv_esv)


        out["rvef"] = _round(_num(metrics.get("rv_ef")) if metrics.get("rv_ef") is not None
                             else (rv_edv - rv_esv) / rv_edv * 100)
    if out.get("lv_sv") is not None and hr:
        out["co"] = _round(out["lv_sv"] * hr / 1000.0, 2)
    if bsa:
        for src, dst in (("lv_edv", "lv_edvi"), ("lv_esv", "lv_esvi"),
                         ("rv_edv", "rv_edvi"), ("rv_esv", "rv_esvi")):
            v = _num(metrics.get(src))
            if v is not None:
                out[dst] = _round(v / bsa)
        if mass is not None:
            out["mass_index"] = _round(mass / bsa)

        if lv_edv is not None and lv_esv is not None and lv_edv > 0:
            out["lv_svi"] = _round((lv_edv - lv_esv) / bsa)
        if rv_edv is not None and rv_esv is not None and rv_edv > 0:
            out["rv_svi"] = _round((rv_edv - rv_esv) / bsa)
        if out.get("co") is not None:
            out["ci"] = _round(out["co"] / bsa, 2)
    # Values that the pipeline computed win over the values computed here (same formulas, unrounded inputs).
    for key, val in (metrics.get("derived") or {}).items():
        if _num(val) is not None:
            out[key] = _round(_num(val), 3 if key == "bsa" else 1)
    return out


_MASS_KEYS = ["myocardial_mass", "mass_index"]
_LV_ONLY_KEYS = [k for k in LV_KEYS if k not in _MASS_KEYS]
QC_FAIL_SCOPE = {
    "LV_ESV_GE_EDV": LV_KEYS,
    "RV_ESV_GE_EDV": RV_KEYS,
    "LV_EMPTY":      _LV_ONLY_KEYS,
    "MYO_EMPTY":     _MASS_KEYS,
    "RV_EMPTY":      RV_KEYS,
}
QC_BLOCK_MARK = "QC 未通過，不判讀"


QC_FAIL_REGIONAL = {"LV_ESV_GE_EDV", "MYO_EMPTY", "LV_EMPTY"}


QC_GEOMETRY_CODES = {"SPACING_MISMATCH", "SHAPE_MISMATCH"}


def qc_geometry_mismatch(qc):
    flags = (qc or {}).get("flags") if isinstance(qc, dict) else None
    return any(isinstance(f, dict) and f.get("code") in QC_GEOMETRY_CODES for f in (flags or []))


_QC_STRUCT_ZH = {"LV": "左心室腔", "RV": "右心室", "MYO": "心肌"}
QC_CODE_TEXT = {
    "SPACING_MISMATCH":    "ED 與 ES 影像的像素間距不同（可能不是同一次檢查的影像）",
    "SHAPE_MISMATCH":      "ED 與 ES 影像大小不同（可能不是同一次檢查的影像）",
    "LV_ESV_GE_EDV":       "左心室收縮末期容積大於或等於舒張末期容積（ED／ES 可能顛倒或分割錯誤）",
    "RV_ESV_GE_EDV":       "右心室收縮末期容積大於或等於舒張末期容積（ED／ES 可能顛倒或分割錯誤）",
    "CROSSCHECK_MISMATCH": "系統內部核對發現部分指標數值有差異，請複核數值",
    "NO_MASK":             "沒有可用的分割結果",
}


def _qc_flag_text(f):
    code, msg = f.get("code"), str(f.get("message") or "")
    if code in QC_CODE_TEXT:
        return QC_CODE_TEXT[code]
    if isinstance(code, str) and code.endswith("_EMPTY") and code[:-6] in _QC_STRUCT_ZH:

        phase = "舒張末期（ED）" if "在 ED" in msg else ("收縮末期（ES）" if "在 ES" in msg else "舒張末期或收縮末期")
        return f"{_QC_STRUCT_ZH[code[:-6]]}在{phase}沒有分割到任何區域，相關指標不輸出"
    return msg

UNIT_UNKNOWN_MARK = "單位未確認，不判讀"


def _missing_input_notes(m):
    lv, rv = [], []
    no_bsa = _num(m.get("bsa")) is None
    if _num(m.get("lv_sv")) is not None and _num(m.get("co")) is None:
        lv.append(NO_HR_NOTE)
    if no_bsa and any(_num(m.get(k)) is not None for k in ("lv_edv", "lv_esv", "myocardial_mass")):
        lv.append(NO_BSA_NOTE_LV)
    if no_bsa and any(_num(m.get(k)) is not None for k in ("rv_edv", "rv_esv")):
        rv.append(NO_BSA_NOTE_RV)
    return {"LV": lv, "RV": rv}


def evaluate_module3_qc(metrics_in):
    qc = metrics_in.get("qc") if isinstance(metrics_in, dict) else None
    if not isinstance(qc, dict) or not qc.get("status"):
        return None
    status = raw_status = str(qc["status"])
    flags = [f for f in (qc.get("flags") or []) if isinstance(f, dict)]
    blocked = set()
    regional_blocked = False
    if status == "FAIL":
        for f in flags:
            if f.get("level") == "FAIL":
                code = f.get("code")
                blocked |= set(QC_FAIL_SCOPE.get(code, LV_KEYS + RV_KEYS))
                if code in QC_FAIL_REGIONAL or code not in QC_FAIL_SCOPE:
                    regional_blocked = True
    geometry = status != "NOT_RUN" and qc_geometry_mismatch(qc)
    if geometry:
        status = "FAIL"
        blocked = set(LV_KEYS + RV_KEYS)
        regional_blocked = True

    msgs = "；".join(t for t in (_qc_flag_text(f) for f in flags if f.get("code") != "NO_MASK") if t)
    if status == "NOT_RUN":
        text = "沒有分割遮罩，未計算任何指標"
    elif status == "FAIL":
        text = f"未通過：{msgs}。受影響的指標不予判讀，也不列入異常發現。"
    elif status == "WARN":
        text = f"有警示：{msgs}。請醫師複核分割結果。"
    else:
        text = "通過"
    return {"status": status, "raw_status": raw_status,
            "geometry_mismatch": geometry,
            "flags": flags, "blocked_keys": sorted(blocked),
            "regional_blocked": regional_blocked,
            "no_mask": status == "NOT_RUN", "messages": msgs, "text": text}


def evaluate_metrics(metrics, patient, qc=None):
    sex = _sex_key(patient)
    demo = _demo_fields(patient)
    demo_bsa = bool(demo & {"height_cm", "weight_kg", "bsa_m2"})
    demo_hr = "hr" in demo
    blocked = set((qc or {}).get("blocked_keys") or [])
    rows, status_map = [], {}

    for key in LV_KEYS + RV_KEYS:
        if key in DERIVED_KEYS and not SHOW_DERIVED_METRICS:
            continue
        spec = REFERENCE_RANGES[key]
        value = _num(metrics.get(key))
        if value is None:
            continue
        if spec[sex] is None:
            lo = hi = None
            status, mark = "na", "未判讀（參考範圍待查核）"
        else:
            lo, hi = spec[sex]
        if key in blocked:
            status, mark = "na", QC_BLOCK_MARK
        elif lo is None:
            pass
        elif value < lo:
            status, mark = "low", "↓ 偏低"
        elif value > hi:
            status, mark = "high", "↑ 偏高"
        else:
            status, mark = "normal", "正常"

        notes = []
        if key == "lvef" and SHOW_EF_SEVERITY:
            pass
        is_demo = ("bsa" in spec["depends"] and demo_bsa) or ("hr" in spec["depends"] and demo_hr)
        if "bsa" in spec["depends"] and demo_bsa:
            notes.append("BSA 為示範值")
        if "hr" in spec["depends"] and demo_hr:
            notes.append("心率為示範值")


        rows.append({
            "key": key, "label": spec["label"], "value": value, "unit": spec["unit"],
            "ref": "待查核" if lo is None else f"{lo}–{hi}", "status": status, "mark": mark, "note": "；".join(notes),
            "section": "LV" if key in LV_KEYS else "RV", "src": spec["src"], "demo": is_demo,
            "qc_blocked": key in blocked,
        })
        status_map[f"{key}_status"] = status
    return rows, status_map


def collect_findings(status_map):
    findings = []
    for code, label, rule in FINDING_RULES:
        try:
            if rule(status_map):
                findings.append({"code": code, "label": label})
        except Exception:
            pass
    return findings


REGIONAL_QC_CODES = {
    "AHA_RVIP_NOT_FOUND":      "{n} 張切片看不到右心室與心肌的交界，不納入 17 節段計算。",
    "AHA_RVIP_LOW_CONFIDENCE": "{n} 張切片的右心室插入點較不確定，已參考相鄰切片校正方向。",


    "AHA_RVIP_ANGLE_JUMP":     "相鄰切片的右心室插入點方向變化較大 {n} 處，已自動平滑。",
    "AHA_PHASE_SLICE_MISSING": "{n} 張切片找不到左心室腔或心肌，該層不計。",
    "AHA_CASE_WARNING":        "節段定位品質檢查有提醒（例如右心室插入點較不確定或部分切片不完整），節段數值請醫師複核。",
    "AHA_CASE_FAIL":           "節段定位品質檢查未通過，節段數值不判讀。",
    "AHA_ORIENTATION_UNVERIFIED": "影像方向無法由檔頭確認，節段位置未經驗證。",
}
REGIONAL_QC_OTHER = "其他節段定位提醒 {n} 項。"
REGIONAL_QC_NO_DETAIL = "節段定位有 {n} 項提醒（明細未記錄）。"
REGIONAL_QC_GLOBAL_OK = "全域指標不受影響。"


def _qc_int(v):
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def regional_qc_text(qc):
    qc = qc or {}
    fails, warns = _qc_int(qc.get("qc_fail_count")), _qc_int(qc.get("qc_warn_count"))
    bd = [b for b in (qc.get("breakdown") or []) if isinstance(b, dict)]
    if not bd:
        return REGIONAL_QC_NO_DETAIL.format(n=fails + warns) if (fails or warns) else ""
    parts, other = [], 0
    for b in bd:
        tpl = REGIONAL_QC_CODES.get(b.get("code"))
        if tpl:
            parts.append(tpl.format(n=b.get("count")))
        else:
            other += _qc_int(b.get("count"))
    other += fails + warns - sum(_qc_int(b.get("count")) for b in bd)
    if other > 0:
        parts.append(REGIONAL_QC_OTHER.format(n=other))
    return "\n".join(parts)


def evaluate_regional(metrics, patient, qc=None):
    if not SHOW_REGIONAL:
        return None
    reg = metrics.get("regional")
    if not isinstance(reg, dict) or not reg.get("segments"):
        return None
    sex = _sex_key(patient)
    blocked = bool((qc or {}).get("regional_blocked"))
    unit = reg.get("thickness_unit")
    unit_ok = unit == "mm"
    rows = []
    for s in sorted(reg["segments"], key=lambda x: x.get("segment_id", 0)):
        sid = s.get("segment_id")
        name = s.get("segment_name", "")
        ed = _num(s.get("thickness_ed_mean_mm"))
        es_mean = _num(s.get("thickness_es_mean_mm"))
        pct = _num(s.get("wall_thickening_pct"))
        passed = s.get("status") == "pass" and ed is not None

        ref_txt, t_status, t_mark = "—", "na", "—"
        if sid in SEGMENT_THICKNESS_REF and passed:
            mlo, mhi, flo, fhi = SEGMENT_THICKNESS_REF[sid]
            lo, hi = (flo, fhi) if sex == "F" else (mlo, mhi)
            ref_txt = f"{lo}–{hi}"
            if blocked:
                t_status, t_mark = "na", QC_BLOCK_MARK
            elif not unit_ok:
                t_status, t_mark = "na", UNIT_UNKNOWN_MARK
            elif not SHOW_THICKNESS_VERDICT:
                t_status, t_mark = "na", "—"
            elif ed < lo:
                t_status, t_mark = "low", "↓ 低於參考"
            elif ed > hi:
                t_status, t_mark = "high", "↑ 高於參考"
            else:
                t_status, t_mark = "normal", "參考範圍內"

        if sid == 17:
            motion = _vocab("not assessed", WALL_MOTION_TERMS)
            reason = "短軸影像無法涵蓋心尖頂（[SM] 建議以長軸評估）"
        elif not passed:
            motion = _vocab("not evaluable due to artifact", WALL_MOTION_TERMS)
            reason = f"節段品管未通過（status = {s.get('status')}）"
        elif blocked:
            motion = _vocab(PENDING, WALL_MOTION_TERMS)
            reason = "分割品質檢查未通過，不判讀"
        else:
            motion = _vocab(PENDING, WALL_MOTION_TERMS)
            reason = "閾值尚未定義"

        rows.append({
            "qc_blocked": blocked,
            "segment_id": sid, "segment_name": name, "segment_name_zh": SEGMENT_NAME_ZH.get(name, name),
            "level": s.get("level"), "status": s.get("status"),
            "thickness_ed_mean_mm": ed, "thickness_es_mean_mm": es_mean,
            "wall_thickening_pct": pct, "thickness_ref": ref_txt,
            "thickness_status": t_status, "thickness_mark": t_mark,
            "wall_motion": motion, "wall_motion_reason": reason,

            "thickness_ed_max_mm": _num(s.get("thickness_ed_max_mm")),
        })

    src = reg.get("segmentation_source")
    src_txt = {"gt": "醫師標註遮罩（Ground Truth）", "pred": "U-Net 預測遮罩"}.get(src, "未標示")
    summary = reg.get("summary", {}) or {}
    return {
        "scheme": reg.get("scheme", "AHA 17-segment"),
        "segmentation_source": src,
        "segmentation_source_text": src_txt,
        "is_ground_truth": src == "gt",
        "summary": summary,
        "qc": reg.get("qc", {}) or {},
        "thickness_unit": unit,
        "thickness_unit_ok": unit_ok,
        "geometry_policy": reg.get("geometry_policy"),
        "qc_blocked": blocked,
        "qc_block_text": (qc or {}).get("messages") if blocked else None,
        "thickness_verdict_enabled": SHOW_THICKNESS_VERDICT,
        "wall_thickness_class": _vocab(PENDING, WALL_THICKNESS_TERMS),
        "rows": rows,
    }


def scmr_coverage(patient, metrics, regional, classification):
    def has(k):
        return _num(metrics.get(k)) is not None
    items = [
        ("I.B",      "病患識別碼",       g(patient, "id", None) is not None),
        ("I.B",      "年齡",             g(patient, "age", None) is not None),
        ("I.B",      "性別",             g(patient, "sex", None) is not None),
        ("I.D.4",    "檢查適應症",       g(patient, "indication", None) is not None),
        ("I.D.1",    "檢查日期",         g(patient, "exam_date", None) is not None),
        ("I.D.6",    "使用序列清單",     True),
        ("I.E",      "身高",             _num(patient.get("height_cm") or patient.get("height")) is not None),
        ("I.E",      "體重",             _num(patient.get("weight_kg") or patient.get("weight")) is not None),
        ("I.E",      "BSA",              has("bsa")),
        ("I.E",      "心率",             _num(g(patient, "hr", None)) is not None),
        ("I.E",      "血壓",             g(patient, "bp", None) is not None),
        ("II.A.1",   "LVEDV",            has("lv_edv")),
        ("II.A.1",   "LVESV",            has("lv_esv")),
        ("II.A.1",   "LVSV",             has("lv_sv")),
        ("II.A.1",   "LVEF",             has("lvef")),
        ("II.A.1",   "LVCO",             has("co")),
        ("II.A.1",   "LVM",              has("myocardial_mass")),
        ("II.A.1.iv", "LVEDVI",          has("lv_edvi")),
        ("II.A.1.iv", "LVESVI",          has("lv_esvi")),
        ("II.A.1.iv", "LVSVI",           has("lv_svi") and REFERENCE_RANGES["lv_svi"]["M"] is not None),
        ("II.A.1.iv", "LVCI",            has("ci")),
        ("II.A.1.iv", "LVMI",            has("mass_index")),
        ("II.A.1.v", "壁厚分類",         False),
        ("II.A.2.i", "區域壁運動（17 節段）", False),
        ("II.A.2.iii", "心室瘤",         False),
        ("II.B.1",   "RVEDV",            has("rv_edv")),
        ("II.B.1",   "RVESV",            has("rv_esv")),
        ("II.B.1",   "RVSV",             has("rv_sv")),
        ("II.B.1",   "RVEF",             has("rvef")),
        ("II.B.1.iv", "RVEDVI",          has("rv_edvi")),
        ("II.B.1.iv", "RVESVI",          has("rv_esvi")),
        ("II.B.3",   "室間隔曲度",       False),
        ("V",        "結論",             True),
    ]
    filled = sum(1 for *_x, ok in items if ok)
    return {
        "filled": filled, "total": len(items), "ratio": round(filled / len(items), 3),
        "definition": "本系統技術上可達成的 SCMR 建議欄位中，實際填入的比例",
        "items": [{"scmr": s, "item": n, "filled": ok} for s, n, ok in items],
    }


def _row(rows, key):
    return next((r for r in rows if r["key"] == key), None)


CLS_NOT_PRODUCED = "疾病分類：未產生研究候選（原因見審閱頁的分析狀態）。"


def _md_paragraphs(text):
    return "\n\n".join(x for x in str(text or "").split("\n") if x.strip())


def make_conclusion(rows, findings, classification, patient, qc=None):
    lines = []
    parts = []
    qc_status = (qc or {}).get("status")


    ef = _row(rows, "lvef")
    if ef and not ef.get("qc_blocked"):
        parts.append(_conclusion_item("左心室射出分率", ef))
    for key, name in (("lv_edv", "左心室舒張末期容積"), ("lv_esv", "左心室收縮末期容積"), ("myocardial_mass", "左心室心肌質量")):
        r = _row(rows, key)
        if r and not r.get("qc_blocked") and r["status"] in ("high", "low"):
            parts.append(_conclusion_item(name, r))
    if qc_status == "NOT_RUN":
        lines.append("本次沒有分割遮罩，無法計算任何定量指標。")
    elif parts:
        lines.append(f"定量結果（參考範圍：{CONCLUSION_REF_SOURCE}，依輸入性別：{_conclusion_sex(patient)}）：")
        lines.extend(parts)
    else:
        lines.append("定量結果：無可用之定量結果。")
    if qc_status == "FAIL":

        lines.append(f"分割品質檢查未通過（{qc['messages']}），故相關指標不予判讀。")
    elif qc_status == "WARN":
        lines.append(f"分割品質檢查有警示（{qc['messages']}）。")
    if findings:
        lines.append("系統標記之異常發現：" + "、".join(f["label"] for f in findings) + "。")
    label = g(classification, "label", "未分類")


    cls_decision = g(classification, "decision_status", None)
    top_zh = g(classification, "top_candidate_zh", None)
    if label == "未分類":
        lines.append(CLS_NOT_PRODUCED)
    elif cls_decision in ("review_required", "predicted") and top_zh:
        ranking = g(classification, "candidate_ranking_zh", None) or []
        lines.append(f"疾病分類研究候選：{top_zh}，非診斷。")
        if ranking:
            lines.append(f"候選排序：{' > '.join(ranking)}。")
    else:

        lines.append(f"疾病分類：{label}。")
    ind = _indication(patient)
    if ind is not None:
        lines.append(f"檢查適應症：{ind}。")

    return "\n".join(lines)


CONCLUSION_REF_SOURCE = "Kawel-Boehm 2020"


def _conclusion_sex(patient):
    s = str(g(patient, "sex", "")).strip()
    if s in ("女", "F", "Female", "female"):
        return "女"
    if s in ("男", "M", "Male", "male"):
        return "男"
    return "未提供（採男性範圍）"


def _conclusion_item(name, r):
    unit = r.get("unit") or ""
    sep = "" if unit in ("%", "") else " "
    verdict = str(r.get("mark") or "").replace("↓ ", "").replace("↑ ", "")
    return f"{name} {_fmt(r['value'])}{sep}{unit}（參考 {r['ref']}{sep}{unit}，{verdict}）"


def _indication(patient):
    v = g(patient, "indication", None)
    v = str(v).strip() if v is not None else ""
    return v or None


def make_query_summary(rows, classification, patient, findings):
    age = g(patient, "age", "未知")
    sex = g(patient, "sex", None)
    sex_txt = f"{sex}性" if sex in ("男", "女") else "性別未提供"
    ef = _row(rows, "lvef")
    if ef is None or ef.get("value") is None:
        ef_txt = "無法計算"
    elif ef.get("qc_blocked"):
        ef_txt = f"{_fmt(ef['value'])}%，品質檢查未通過、不判讀"
    else:
        ef_txt = f"{_fmt(ef['value'])}%"
    ft = "、".join(f["label"] for f in findings) if findings else "無"
    top_zh = g(classification, "top_candidate_zh", None)
    cls_txt = (f"疾病分類研究候選：{top_zh}（研究分數，非診斷）。" if top_zh
               else "疾病分類：未產生研究候選。")
    ind = _indication(patient)
    ind_txt = f"檢查適應症：{ind}。" if ind else ""
    return (f"{age} 歲{sex_txt}。{ind_txt}研究用原型系統量測：LVEF {ef_txt}（異常發現：{ft}）。"
            f"{cls_txt}"
            f"請依 ESC／AHA 指引，整理與上述量測相關的指引內容及建議的後續檢查方向，供醫師參考；不作診斷。")


MODULE5_INPUT_SCHEMA = "1"
MODULE5_NOT_DIAGNOSIS = "研究候選，非診斷；分數為研究分數（非機率）"

CASE_JSON_MAP = {
    "clinical_metrics": "module5_input.metrics（全部指標）；module5_input.findings 只含偏高／偏低的指標；"
                        "完整列在 report.json 頂層 metric_rows",
    "aha17": "module5_input.regional",
    "disease_candidates": "module5_input.research_candidate",
    "qc": "report.json 頂層 module3_qc；module5_input.assessable／not_assessable_reasons／blocked_keys",
    "patient": "module5_input.patient（case.json 沒有年齡與性別，這是本欄位多出來的部分）",
    "note": "壁厚用節段平均值；HCM 看最大值（module5_input.regional 兩者都有，最大值不套門檻）。",
}


THICKNESS_BASIS = ("節段壁厚為節段平均值（Laplace 流線，切片加權）；最大值為節段內取樣點最大值；"
                   "增厚率以平均壁厚計算（ES 平均壁厚 − ED 平均壁厚）÷ ED 平均壁厚 × 100。")
MAX_THICKNESS_LIMITATION = DEFAULT_LIMITATIONS[-1]


def build_module5_input(patient, m, rows, qc3, regional, cls_payload, findings, query, conclusion=None):
    reasons = []
    if qc3 and qc3.get("no_mask"):
        reasons.append("沒有分割遮罩，無法計算指標")
    elif qc3 and qc3.get("regional_blocked"):


        scope = "所有指標都不可信" if qc3.get("geometry_mismatch") else "左心室或心肌的數值不可信"
        reasons.append(f"分割品質檢查未通過，{scope}（{qc3.get('messages')}）")
    assessable = not reasons


    blocked = {}
    for k in (qc3 or {}).get("blocked_keys") or []:
        blocked[k] = "分割品質檢查未通過，不判讀"
    for k in LV_KEYS + RV_KEYS:
        if k in DERIVED_KEYS and not SHOW_DERIVED_METRICS:
            continue
        if _num(m.get(k)) is None and k not in blocked:
            blocked[k] = "無法計算"

    sex = _sex_key(patient)
    def _metric_item(r):
        spec = REFERENCE_RANGES.get(r["key"], {})
        lo_hi = spec.get(sex) or (None, None)
        return {"key": r["key"], "label": r["label"], "value": r["value"], "unit": r["unit"],
                "ref_low": lo_hi[0], "ref_high": lo_hi[1], "status": r["status"], "mark": r["mark"],
                "ref_sex": sex, "source": r.get("src")}

    fnd = [_metric_item(r) for r in rows if r.get("status") in ("high", "low") and not r.get("qc_blocked")]


    mets = [_metric_item(r) for r in rows if not r.get("qc_blocked") and r["key"] not in blocked]

    reg_out = None
    if regional:
        reg_out = {
            "thickness_verdict_enabled": regional.get("thickness_verdict_enabled"),
            "thickness_unit": regional.get("thickness_unit"),
            "segmentation_source": regional.get("segmentation_source"),
            "qc_blocked": regional.get("qc_blocked"),

            "thickness_basis": THICKNESS_BASIS,
            "summary": {k: _num((regional.get("summary") or {}).get(k))
                        for k in ("wall_thickness_ed_mean_mm", "wall_thickness_ed_max_mm",
                                  "wall_thickness_es_mean_mm", "wall_thickening_pct_mean")},
            "segments": [{"segment_id": s["segment_id"], "segment_name_zh": s["segment_name_zh"],
                          "status": s["status"], "thickness_ed_mean_mm": s["thickness_ed_mean_mm"],
                          "thickness_ed_max_mm": s.get("thickness_ed_max_mm"),
                          "wall_thickening_pct": s["wall_thickening_pct"], "thickness_ref": s["thickness_ref"],
                          "thickness_status": s["thickness_status"]} for s in regional.get("rows", [])],
        }

    cp = cls_payload or {}
    research = {k: cp.get(k) for k in ("label", "decision_status", "top_candidate", "top_candidate_zh",
                                       "candidate_ranking", "candidate_ranking_zh", "research_scores",
                                       "score_semantics")}


    research["original_model"] = cp.get("original_model")
    cls_row = _cls_method_row(cp)
    research["model_source"] = cls_row[1] if cls_row else None
    research["note"] = MODULE5_NOT_DIAGNOSIS

    # The limitation sentences are the module 5 spec text (same order as the spec section 3-1).
    limitations = list(DEFAULT_LIMITATIONS)
    if SHOW_THICKNESS_VERDICT:
        limitations = [x for x in limitations if not x.startswith("節段壁厚未作")]

    h = patient.get("height_cm") or patient.get("height")
    w = patient.get("weight_kg") or patient.get("weight")
    return {
        "schema_version": MODULE5_INPUT_SCHEMA,
        "assessable": assessable,
        "not_assessable_reasons": reasons,
        "blocked_keys": sorted(blocked),
        "blocked_reasons": blocked,


        "patient": {"age": g(patient, "age", None), "sex": g(patient, "sex", None),
                    "height_cm": _num(h), "weight_kg": _num(w), "bsa": m.get("bsa"),
                    "indication": _indication(patient), "history": g(patient, "history", None),
                    "bp": g(patient, "bp", None), "hr": _num(g(patient, "hr", None))},
        "findings": fnd,
        "metrics": mets,


        "system_conclusion": conclusion,
        "abnormal_findings": [{"code": f.get("code"), "label": f.get("label")} for f in (findings or [])],
        "regional": reg_out,
        "research_candidate": research,
        "limitations": limitations,
        "retrieval_query": query if assessable else "",
        "case_json_map": CASE_JSON_MAP,
    }


GT_TEXT_ACDC = "ACDC 醫師標註遮罩（Ground Truth）"
GT_TEXT_UPLOAD = "使用者上傳之標註遮罩（檔名標示為 GT，來源未驗證）"


def _is_acdc_demo(patient):
    return isinstance(patient, dict) and patient.get("data_source") == "acdc_demo"


def _gt_text(patient):
    return GT_TEXT_ACDC if _is_acdc_demo(patient) else GT_TEXT_UPLOAD


def _seg_code(seg_source):
    s = str(seg_source or "")
    if "無遮罩" in s:
        return "none"
    if "GT" in s:
        return "gt"
    if "預測" in s or "pred" in s.lower():
        return "pred"
    return None


def _display_provenance(metrics, patient, regional):
    meta = metrics.get("_meta", {}) or {}
    g_code = _seg_code(meta.get("segmentation_source"))
    r_code = (regional or {}).get("segmentation_source")
    out = []
    parts = []
    if g_code == "gt":
        parts.append("全域指標")
    if regional and regional.get("is_ground_truth"):
        parts.append("區域壁厚（17 節段）")
    if parts:
        out.append(f"{'與'.join(parts)}以{_gt_text(patient)}計算，非本系統模型預測，僅供流程展示。")
    if _demo_fields(patient):
        out.append("病患生理資料（身高、體重、BSA、心率等）為示範輸入值，並非影像病患之真實資料；"
                   "依賴其計算之 indexed 值、CO、CI 僅供流程展示。")
    names = {"gt": "標註遮罩（GT）", "pred": "U-Net 預測遮罩"}
    if g_code in names and r_code in names and g_code != r_code:
        out.append(f"全域指標與區域壁厚的遮罩來源不同（全域：{names[g_code]}；區域：{names[r_code]}）。")
    return out


def _reg_src_display(reg, patient):
    if reg.get("is_ground_truth"):
        return _gt_text(patient)
    return reg.get("segmentation_source_text") or "未標示"


def _seg_location_note(qc):
    qc = qc or {}
    if qc.get("case_status") in ("PASS", None):
        return ""

    txt = regional_qc_text(qc) or "節段定位有提醒（明細未記錄）。"
    return txt + "\n" + REGIONAL_QC_GLOBAL_OK


_TECH_NOTE_RE = re.compile(r"[A-Za-z]\w*(Error|Exception)\b|Traceback|[A-Za-z]:[\\/]|/[\w.\-]+/[\w.\-]+|不合規格|寫入失敗")
M5_FAILED_PLAIN = "系統處理時發生問題；如持續發生請洽系統管理人員。"


def _plain_m5_note(note):
    note = str(note or "").strip()
    if not note:
        return "原因未記錄"
    return M5_FAILED_PLAIN if _TECH_NOTE_RE.search(note) else note


def _qc_banner_text(qc):
    if not qc:
        return ""
    st = qc.get("status")
    if st == "FAIL":
        return f"⚠ 分割品質檢查未通過：{qc.get('messages')}。受影響的指標不予判讀，也不列入異常發現。"
    if st == "WARN":
        return f"⚠ 分割品質檢查有警示：{qc.get('messages')}。請複核分割結果。"
    if st == "NOT_RUN":
        return f"⚠ {qc.get('text')}"
    return ""


def data_provenance(metrics, patient, regional):
    meta = metrics.get("_meta", {}) or {}
    demo = sorted(_demo_fields(patient))
    notes = [
        f"全域指標（容積、EF、心肌質量）：{meta.get('segmentation_source', '未標示')}。",
    ]
    if regional:
        notes.append(f"區域壁厚（17 節段）：{regional['segmentation_source_text']}"
                     + ("——非本系統模型預測，僅供流程展示。" if regional["is_ground_truth"] else "。"))
    if demo:
        notes.append("病患生理資料（身高、體重、BSA、心率等）為示範輸入值，並非影像病患之真實資料；"
                     "依賴其計算之 indexed 值、CO、CI 僅供流程展示。")
    notes.append(f"參考範圍：Kawel-Boehm et al. 2020（乳頭肌計入{'血池' if PAPILLARY_CONVENTION == 'blood_pool' else '心肌'}）"
                 + "。")
    return {"demo_fields": demo, "notes": notes,
            "display_notes": _display_provenance(metrics, patient, regional),
            "global_source": meta.get("segmentation_source"),
            "regional_source": regional["segmentation_source"] if regional else None,
            "papillary_convention": PAPILLARY_CONVENTION, "papillary_confirmed": PAPILLARY_CONFIRMED}


def _exam_info(patient, bsa):
    demo = _demo_fields(patient)
    tag = lambda f: "（示範值）" if f in demo else ""
    h = patient.get("height_cm") or patient.get("height")
    w = patient.get("weight_kg") or patient.get("weight")

    NA = "未提供"
    hr, bp = g(patient, "hr", None), g(patient, "bp", None)
    hr_txt = f"{hr} bpm{tag('hr')}" if hr is not None else NA
    bp_txt = f"{bp} mmHg" if bp is not None else NA
    age, sex = g(patient, "age", None), g(patient, "sex", None)


    birthdate = g(patient, "birthdate", None)
    age_txt = (f"{age} 歲（依出生日期計算）" if birthdate is not None else f"{age} 歲") if age is not None else NA
    return [
        ("病歷號", g(patient, "id", NA)),
        ("姓名", g(patient, "name", NA)),
        ("出生日期", birthdate if birthdate is not None else NA),
        ("年齡 / 性別", f"{age_txt} / {sex if sex is not None else NA}"),
        ("身高 / 體重", f"{f'{_fmt(_num(h))} cm' if _num(h) is not None else NA} / "
                        f"{f'{_fmt(_num(w))} kg' if _num(w) is not None else NA}{tag('height_cm')}"),
        ("體表面積 BSA", f"{_fmt(bsa)} m²（Mosteller）{tag('bsa_m2')}" if bsa is not None else NA),
        ("心率 / 血壓", f"{hr_txt} / {bp_txt}"),
        ("既往病史", g(patient, "history", NA)),
        ("檢查日期", g(patient, "exam_date", "未提供")),
        ("檢查適應症", g(patient, "indication", "未提供")),
        ("與先前檢查比較", "無先前檢查資料"),
    ]


CLS_MODEL_METHOD = "研究用隨機森林模型（以 ACDC 訓練資料之人工標註特徵訓練；未經外部驗證）"
CLS_MODEL_PRED_NOTE = "本例套用於自動分割結果，與訓練資料來源不同"


def _cls_method_row(classification):
    if not isinstance(classification, dict) or not g(classification, "top_candidate_zh", None):
        return None
    text = CLS_MODEL_METHOD
    if g(classification, "mask_source", None) == "pred":
        text += "；" + CLS_MODEL_PRED_NOTE
    return ("疾病分類模型", text)


def _exam_method(seg_source=None, classification=None, patient=None, qc=None):


    demo = _is_acdc_demo(patient)
    code = _seg_code(seg_source)
    if code == "none":
        method = "本次沒有分割遮罩，未計算臨床指標"
    elif code == "gt":
        method = ("醫師標註遮罩（ACDC Ground Truth）→ 臨床指標計算（本次未使用 U-Net 自動分割）" if demo
                  else "使用者上傳之標註遮罩（檔名標示為 GT，來源未驗證）→ 臨床指標計算")
    elif code == "pred":
        method = "深度學習（U-Net）自動分割 → 臨床指標計算"
    else:
        method = "分割遮罩 → 臨床指標計算（遮罩來源未標示）"
    seq = ("Cine SSFP 短軸電影序列（ACDC 公開資料集，Bernard et al., 2018；1.5T / 3.0T）" if demo
           else "短軸 cine MRI（使用者上傳；序列與掃描參數未提供）")
    rows = [
        ("使用序列", seq),
        ("分析方法", method),
        ("參考值來源", f"Kawel-Boehm et al., J Cardiovasc Magn Reson 2020;22:87（成人 SSFP；乳頭肌計入"
                       f"{'血池' if PAPILLARY_CONVENTION == 'blood_pool' else '心肌'}"
                       "）"),
    ]
    frames = (patient or {}).get("exam_frames") if isinstance(patient, dict) else None
    if isinstance(frames, dict) and frames.get("ed") is not None:
        src = {"user": "使用者選擇", "auto": "系統自動選擇", "dataset": "資料集提供"}.get(frames.get("source"), "")
        es = frames.get("es")
        txt = f"ED 第 {frames['ed']} 幀／ES " + (f"第 {es} 幀" if es is not None else "無") + (f"（{src}" if src else "")
        if frames.get("source") == "user" and frames.get("auto_ed") is not None:
            txt += f"；系統建議 ED 第 {frames['auto_ed']} 幀／ES 第 {frames.get('auto_es')} 幀"
        rows.insert(1, ("ED / ES 幀", txt + ("）" if src else "")))
    if (qc or {}).get("status") == "PASS":
        rows.append(("分割品質檢查", "通過"))
    cls_row = _cls_method_row(classification)
    if cls_row:
        rows.append(cls_row)
    return rows


def build_markdown(ctx):
    L = []
    add = L.append
    add("# 心臟 MRI 初步建議報告")
    add("")
    add(f"報告產生時間：{ctx['generated_at']}　｜　{REPORT_VERSION}（依 SCMR 2022 報告指引架構）" if SHOW_META_LINE
        else f"報告產生時間：{ctx['generated_at']}")
    add("")
    for n in ctx["provenance"]["display_notes"]:
        add(f"> ⚠ {n}")
    qbox = _qc_banner_text(ctx.get("qc"))
    if qbox:
        add(f"> {qbox}")
    add("")

    add("## 一、檢查資訊")
    add("")
    for k, v in ctx["exam_info"]:
        add(f"- {k}：{v}")
    add("")

    add("## 二、檢查方法")
    add("")
    for k, v in ctx["exam_method"]:
        add(f"- {k}：{v}")
    add("")

    add("## 三、影像發現")
    add("")
    add("### 3.1 左心室結構與功能")
    add("")
    qc = ctx.get("qc")
    if not any(r["section"] == "LV" for r in ctx["rows"]):
        add("無法計算：沒有分割遮罩，未產生任何指標。" if (qc and qc["no_mask"]) else "未評估：沒有可用的左心室指標。")
    else:
        add("| 指標 | 數值 | 單位 | 參考範圍 | 判定 |")
        add("|------|------|------|---------|------|")
        for r in ctx["rows"]:
            if r["section"] != "LV":
                continue
            note = f"（{r['note']}）" if r["note"] else ""
            add(f"| {r['label']} | {_fmt(r['value'])} | {r['unit']} | {r['ref']} | {r['mark']}{note} |")
    add("")
    if any(r["section"] == "LV" for r in ctx["rows"]):
        for t in _table_note_lines(ctx, "LV"):
            add(f"> {t}")
            add("")

    add("### 3.2 右心室結構與功能")
    add("")
    rv_rows = [r for r in ctx["rows"] if r["section"] == "RV"]
    if rv_rows:
        add("| 指標 | 數值 | 單位 | 參考範圍 | 判定 |")
        add("|------|------|------|---------|------|")
        for r in rv_rows:
            add(f"| {r['label']} | {_fmt(r['value'])} | {r['unit']} | {r['ref']} | {r['mark']} |")
        add("")
        notes_rv = _table_note_lines(ctx, "RV")
        for i, t in enumerate(notes_rv):
            add(f"> {t}")
            if i < len(notes_rv) - 1:
                add("")
    elif ctx.get("qc") and ctx["qc"]["no_mask"]:
        add("無法計算：沒有分割遮罩，未產生任何指標。")
    else:
        add("未評估：本次沒有取得右心室容積（遮罩中沒有右心室），故 RVEDV / RVESV / RVEF 及其指數化值、室間隔曲度均未評估。")
    add("")

    add("### 3.3 區域分析（AHA 17 節段）")
    add("")
    reg = ctx["regional"]
    if reg:
        qc = reg["qc"]
        show_verdict = reg.get("thickness_verdict_enabled", True)
        add(f"- 壁厚來源：{_reg_src_display(reg, ctx.get('patient'))}")
        if reg.get("qc_blocked"):
            add(f"- ⚠ 分割品質檢查未通過（{reg.get('qc_block_text')}）：本節只列數值，不判讀，也不列入異常發現。")
        if not reg.get("thickness_unit_ok"):
            add("- ⚠ 這份區域資料沒有標示壁厚單位（舊版計算，數值可能是體素單位而不是 mm）：壁厚只列數值，不判讀。")
        loc = _seg_location_note(qc)
        for t in (loc.split("\n") if loc else []):
            add(f"- {t}")

        add(f"- 最大舒張末期壁厚：{_fmt(reg['summary'].get('wall_thickness_ed_max_mm'))} mm")
        add("")
        if show_verdict:
            add("| # | 節段 | ED 壁厚 (mm) | 參考 (mm) | 判定 | ES 壁厚 (mm) | 增厚率 (%) |")
            add("|---|------|------|------|------|------|------|")
        else:
            add("| # | 節段 | ED 壁厚 (mm) | 參考 (mm) | ES 壁厚 (mm) | 增厚率 (%) |")
            add("|---|------|------|------|------|------|")
        for s in reg["rows"]:
            verdict = f" {s['thickness_mark']} |" if show_verdict else ""
            add(f"| {s['segment_id']} | {s['segment_name_zh']} | {_fmt(s['thickness_ed_mean_mm'], 1)} | {s['thickness_ref']} |"
                f"{verdict} {_fmt(s['thickness_es_mean_mm'], 1)} | {_fmt(s['wall_thickening_pct'], 1)} |")
        add("")
        if not show_verdict:
            add(f"> {THICKNESS_VERDICT_OFF_NOTE}")
        add("> 節段壁厚參考範圍：Kawel-Boehm 2020 Table 26。")
    elif ctx.get("qc") and ctx["qc"]["no_mask"]:
        add("無法計算：沒有分割遮罩。")
    elif ctx.get("regional_note"):
        add(REGIONAL_NA_TEXT)
    else:
        add("未評估：無區域分析資料。")
    add("")

    figs = ctx.get("figures") or {}
    if any(figs.get(k) for k, _t in FIGURE_ORDER):
        add("### 3.4 分析影像（由分析流程產生）")
        add("")
        for key, title in FIGURE_ORDER:
            if figs.get(key):
                add(f"![{title}]({key}.png)")
                add("")
        add(f"> {FIGURE_NOTE}")
        add("")

    if SHOW_NOT_ASSESSED:
        add("### 3.5 未評估項目聲明")
        add("")
        for sec, item, text in ctx["not_assessed"]:
            add(f"- **{item}**（SCMR {sec}）：{text}")
        add("")

    add("## 四、結論")
    add("")


    m5o = ctx.get("module5_output") or {}
    if m5o.get("status") == "done":
        add("### 4.1 結論與建議（大型語言模型草稿）")
        add("")
        add(f"> **{M5_DISCLAIMER}**")
        add(">")
        for line in (str(m5o.get("text") or "").splitlines() or [""]):
            add(f"> {line}")
        add("")
        cites = _m5_citations(m5o)
        if cites:
            add("引用：")
            for c in cites:
                add(f"- {c}")
            add("")
        add(f"模型：{m5o.get('model') or '未標示'}")
        add("")
        add("### 4.2 系統自動摘要")
        add("")
        add(_md_paragraphs(ctx["conclusion"]))
    else:
        add(_md_paragraphs(ctx["conclusion"]))
        if m5o.get("status") in ("failed", "skipped"):
            add("")
            add(f"{M5_NOT_MADE}{_plain_m5_note(m5o.get('note'))}")
    add("")

    add("## 五、免責與簽核")
    add("")
    add(f"- 報告狀態：**初步報告（未經判讀醫師簽署）**")
    add(f"- {DISCLAIMER}")
    add("- 判讀醫師：＿＿＿＿＿＿＿＿　　簽署日期：＿＿＿＿＿＿＿＿")
    add("")
    return "\n".join(L)


STATUS_CLASS = {"normal": "ok", "high": "bad", "low": "bad", "na": "na"}


def build_html(ctx):
    e = lambda x: _html.escape(str(x if x is not None else "—"))

    def metric_table(section):
        trs = []
        for r in ctx["rows"]:
            if r["section"] != section:
                continue


            note = "".join(f'<span class="{"demo" if t.endswith("為示範值") else "rownote"}">{e(t)}</span>'
                           for t in str(r["note"] or "").split("；") if t.strip())
            trs.append(f'<tr><td>{e(r["label"])}</td><td class="num"><b>{e(_fmt(r["value"]))}</b></td>'
                       f'<td class="unit">{e(r["unit"])}</td><td class="num ref">{e(r["ref"])}</td>'
                       f'<td><span class="pill {STATUS_CLASS[r["status"]]}">{e(r["mark"])}</span>{note}</td></tr>')
        return trs

    lv = metric_table("LV")
    rv = metric_table("RV")
    m3qc = ctx.get("qc")
    no_mask = bool(m3qc and m3qc["no_mask"])

    qbox = _qc_banner_text(m3qc)
    qc_block = f'<div class="warn">{e(qbox)}</div>' if qbox else ""
    if lv:
        lv_html = ('<table><thead><tr><th>指標</th><th class="num">數值</th><th>單位</th>'
                   '<th class="num">參考範圍</th><th>判定</th></tr></thead><tbody>' + "".join(lv) + "</tbody></table>")
    else:
        lv_html = ('<div class="na-box"><b>無法計算</b>：沒有分割遮罩，未產生任何指標。</div>' if no_mask
                   else '<div class="na-box"><b>未評估</b>：沒有可用的左心室指標。</div>')

    m5o = ctx.get("module5_output") or {}

    base_concl = f'<div class="concl" style="white-space:pre-wrap">{e(ctx["conclusion"])}</div>'
    if m5o.get("status") == "done":
        cites = _m5_citations(m5o)
        cite_html = ("<p class=\"hint\">引用：</p><ul class=\"na\">" + "".join(f"<li>{e(c)}</li>" for c in cites) + "</ul>") if cites else ""
        concl_html = (f'<h3>4.1 結論與建議（大型語言模型草稿）</h3>'
                      f'<div class="warn"><b>{e(M5_DISCLAIMER)}</b></div>'
                      f'<div class="concl" style="white-space:pre-wrap">{e(m5o.get("text") or "")}</div>'
                      f'{cite_html}<p class="hint">模型：{e(m5o.get("model") or "未標示")}</p>'
                      f'<h3>4.2 系統自動摘要</h3>{base_concl}')
    elif m5o.get("status") in ("failed", "skipped"):
        concl_html = base_concl + f'<p class="hint">{e(M5_NOT_MADE)}{e(_plain_m5_note(m5o.get("note")))}</p>'
    else:
        concl_html = base_concl


    basis_lv = "".join(f'<p class="hint">{e(t)}</p>' for t in _table_note_lines(ctx, "LV")) if lv else ""
    basis_rv = "".join(f'<p class="hint">{e(t)}</p>' for t in _table_note_lines(ctx, "RV")) if rv else ""
    if rv:
        rv_html = ('<table><thead><tr><th>指標</th><th class="num">數值</th><th>單位</th>'
                   '<th class="num">參考範圍</th><th>判定</th></tr></thead><tbody>' + "".join(rv) + "</tbody></table>")
    elif no_mask:
        rv_html = '<div class="na-box"><b>無法計算</b>：沒有分割遮罩，未產生任何指標。</div>'
    else:
        rv_html = ('<div class="na-box"><b>未評估</b>：本次沒有取得右心室容積（遮罩中沒有右心室），故 RVEDV / RVESV / RVEF '
                   '及其指數化值、室間隔曲度均未評估。</div>')

    reg = ctx["regional"]
    if reg:
        qc = reg["qc"]

        warn_gt = (f'<div class="warn">⚠ 區域壁厚來自<b>{e(_gt_text(ctx.get("patient")))}</b>，非本系統模型預測，僅供流程展示。</div>'
                   if reg["is_ground_truth"] else "")
        warn_m3qc = (f'<div class="warn">⚠ 分割品質檢查<b>未通過</b>（{e(reg.get("qc_block_text"))}）：'
                     '本節只列數值，不判讀，也不列入異常發現。</div>' if reg.get("qc_blocked") else "")
        warn_unit = ('<div class="warn">⚠ 這份區域資料沒有標示壁厚單位（舊版計算，數值可能是體素單位而不是 mm）：'
                     '壁厚只列數值，不判讀。</div>' if not reg.get("thickness_unit_ok") else "")

        show_verdict = reg.get("thickness_verdict_enabled", True)
        loc = _seg_location_note(qc)
        loc_html = (f'<div class="warn">{"<br>".join(e(t) for t in loc.split(chr(10)))}</div>'
                    if loc else "")
        seg_trs = []
        for s in reg["rows"]:
            verdict_td = (f'<td><span class="pill {STATUS_CLASS[s["thickness_status"]]}">{e(s["thickness_mark"])}</span></td>'
                          if show_verdict else "")
            seg_trs.append(
                f'<tr><td class="num">{e(s["segment_id"])}</td><td>{e(s["segment_name_zh"])}</td>'
                f'<td class="num">{e(_fmt(s["thickness_ed_mean_mm"], 1))}</td><td class="num ref">{e(s["thickness_ref"])}</td>'
                f'{verdict_td}'
                f'<td class="num">{e(_fmt(s["thickness_es_mean_mm"], 1))}</td>'
                f'<td class="num">{e(_fmt(s["wall_thickening_pct"], 1))}</td></tr>')
        verdict_th = "<th>判定</th>" if show_verdict else ""

        seg_cols = ('<colgroup><col style="width:36px"><col><col style="width:88px"><col style="width:88px">'
                    + ('<col>' if show_verdict else '') + '<col style="width:88px"><col style="width:88px"></colgroup>')
        reg_html = f"""
      {warn_gt}
      {warn_m3qc}
      {warn_unit}
      {loc_html}
      <p class="kv1">最大舒張末期壁厚 <b>{e(_fmt(reg['summary'].get('wall_thickness_ed_max_mm')))} mm</b></p>
      <table class="seg">{seg_cols}<thead><tr><th class="num">#</th><th>節段</th><th class="num">ED 壁厚<br>(mm)</th>
        <th class="num">參考<br>(mm)</th>{verdict_th}<th class="num">ES 壁厚<br>(mm)</th><th class="num">增厚率<br>(%)</th>
        </tr></thead><tbody>{''.join(seg_trs)}</tbody></table>
      {('<p class="hint">' + e(THICKNESS_VERDICT_OFF_NOTE) + '</p>') if not show_verdict else ''}
      <p class="hint">節段壁厚參考範圍：Kawel-Boehm 2020 Table 26。</p>"""
    elif no_mask:
        reg_html = '<div class="na-box"><b>無法計算</b>：沒有分割遮罩。</div>'
    elif ctx.get("regional_note"):
        reg_html = f'<div class="na-box">{e(REGIONAL_NA_TEXT)}</div>'
    else:
        reg_html = '<div class="na-box"><b>未評估</b>：無區域分析資料。</div>'

    figs = ctx.get("figures") or {}
    aha_img = (f'<figure class="fig"><img src="{figs["aha17"]}" alt="AHA 17 節段靶心圖"><figcaption>AHA 17 節段靶心圖'
               '（分析流程產生）</figcaption></figure>') if figs.get("aha17") else ""
    fig_items = "".join(f'<figure class="fig"><img src="{figs[k]}" alt="{e(t)}"><figcaption>{e(t)}</figcaption></figure>'
                        for k, t in FIGURE_ORDER if k != "aha17" and figs.get(k))
    fig_html = (f'<h3>3.4 分析影像（由分析流程產生）</h3>{fig_items}<p class="hint">{e(FIGURE_NOTE)}</p>'
                if fig_items else "")
    na_html = "".join(f'<li><b>{e(item)}</b><span class="sec">SCMR {e(sec)}</span><br>{e(text)}</li>'
                      for sec, item, text in ctx["not_assessed"])
    info_html = "".join(f'<div><span class="k">{e(k)}</span>{e(v)}</div>' for k, v in ctx["exam_info"])
    method_html = "".join(f'<div><span class="k">{e(k)}</span>{e(v)}</div>' for k, v in ctx["exam_method"])
    prov_notes = ctx["provenance"]["display_notes"]
    prov_html = "".join(f"<li>{e(n)}</li>" for n in prov_notes)
    cov = ctx["coverage"]
    meta_line = (f'報告產生時間：{e(ctx["generated_at"])}　｜　{REPORT_VERSION}（依 SCMR 2022 報告指引架構）　｜　'
                 f'SCMR 可達欄位覆蓋率 {cov["filled"]}/{cov["total"]}') if SHOW_META_LINE else f'報告產生時間：{e(ctx["generated_at"])}'

    return f"""<!DOCTYPE html>
<html lang="zh-TW"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>心臟 MRI 初步建議報告 - {e(g(ctx['patient'], 'id'))}</title>
<style>
  :root {{ --ink:#1c2430; --mute:#6b7684; --line:#dfe4ea; --bg:#f4f6f8; --card:#fff;
          --ok:#1f7a45; --okbg:#e8f5ec; --bad:#b3261e; --badbg:#fdecea; --amber:#8a5a00; --amberbg:#fff4d6;
          --na:#5b6573; --nabg:#eef1f4; --accent:#1f4e79; }}
  /* System fonts only: PingFang TC on macOS, Microsoft JhengHei on Windows, Noto Sans CJK TC on Linux. */
  * {{ box-sizing:border-box; }}
  @page {{ size:A4; margin:12mm 10mm;
          @bottom-center {{ content:"第 " counter(page) " 頁，共 " counter(pages) " 頁"; font-size:10px; color:#6b7785;
                            font-family:"PingFang TC","Noto Sans TC","Microsoft JhengHei",sans-serif; }} }}   /* page number on each PDF page */
  html, body {{ -webkit-print-color-adjust:exact; print-color-adjust:exact; }}   /* keep the fills when printed */
  body {{ margin:0; background:var(--bg); color:var(--ink); font:14px/1.65 -apple-system,"PingFang TC","Noto Sans TC","Microsoft JhengHei","Noto Sans CJK TC",sans-serif; }}
  .page {{ max-width:900px; margin:24px auto; background:var(--card); padding:36px 44px; border-radius:6px;
          box-shadow:0 1px 3px rgba(0,0,0,.08); }}
  header {{ border-bottom:3px solid var(--accent); padding-bottom:12px; margin-bottom:18px; }}
  h1 {{ margin:0; font-size:24px; color:var(--accent); letter-spacing:1px; }}
  .meta {{ color:var(--mute); font-size:12px; margin-top:4px; }}
  h2 {{ font-size:20px; color:var(--accent); border-left:4px solid var(--accent); padding-left:10px; margin:28px 0 10px; }}
  h3 {{ font-size:16px; margin:20px 0 8px; }}
  .prov {{ background:var(--amberbg); color:var(--amber); border:1px solid #f0d58a; border-radius:5px; padding:10px 14px 10px 30px; font-size:12.5px; margin:0 0 6px; }}
  .prov li {{ margin:2px 0; }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:6px 24px; }}
  .grid div {{ padding:3px 0; border-bottom:1px dotted var(--line); }}
  .k {{ display:inline-block; min-width:108px; color:var(--mute); }}
  .grid1 div {{ padding:3px 0; border-bottom:1px dotted var(--line); }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }}   /* aligned digits */
  th, td {{ padding:6px 8px; border-bottom:1px solid var(--line); text-align:left; vertical-align:middle; }}
  th {{ background:#f0f3f6; font-weight:600; font-size:12px; color:#3a4654; }}
  td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }}
  table.seg {{ width:auto; }}   /* column widths: see colgroup */
  td.ref, td.unit {{ color:var(--mute); }}
  .en {{ display:block; color:var(--mute); font-size:11px; }}
  .pill {{ display:inline-block; padding:1px 8px; border-radius:10px; font-size:12px; white-space:nowrap; }}
  .pill.ok {{ color:var(--ok); background:var(--okbg); }}
  .pill.bad {{ color:var(--bad); background:var(--badbg); font-weight:600; }}
  .pill.na {{ color:var(--na); background:var(--nabg); }}
  .pill.pending {{ color:var(--amber); background:var(--amberbg); }}
  .demo {{ margin-left:6px; font-size:11px; color:var(--amber); }}
  .rownote {{ margin-left:6px; font-size:11px; color:var(--mute); }}
  .hint {{ color:var(--mute); font-size:11.5px; margin:6px 0 0; }}
  .warn {{ background:var(--amberbg); color:var(--amber); border-radius:5px; padding:7px 12px; margin:6px 0; font-size:13px; }}
  .info {{ background:var(--nabg); border-radius:5px; padding:7px 12px; margin:6px 0; font-size:13px; }}
  .na-box {{ background:var(--nabg); color:var(--na); border-radius:5px; padding:10px 14px; }}
  .kv1 {{ margin:8px 0; }}
  .fig {{ margin:10px 0 14px; break-inside:avoid; }}
  .fig img {{ display:block; max-width:100%; height:auto; border-radius:4px; background:#fff; }}
  .fig figcaption {{ color:var(--mute); font-size:12px; margin-top:4px; }}
  ul.na {{ padding-left:18px; margin:0; }}
  ul.na li {{ margin:6px 0; }}
  .sec {{ margin-left:8px; font-size:11px; color:var(--mute); }}
  .concl {{ background:#f7f9fb; border:1px solid var(--line); border-radius:5px; padding:12px 16px; }}
  .sign {{ border:1px solid var(--line); border-radius:5px; padding:12px 16px; }}
  .sign .status {{ color:var(--bad); font-weight:600; }}
  .sigline {{ display:flex; gap:40px; margin-top:14px; }}
  .sigline span {{ flex:1; border-bottom:1px solid #9aa5b1; padding-bottom:2px; color:var(--mute); }}
  @media (max-width:640px) {{ .page {{ padding:20px 16px; margin:0; }} .grid {{ grid-template-columns:1fr; }} }}
  @media print {{ body {{ background:#fff; font-size:12.5px; }} .page {{ box-shadow:none; margin:0; max-width:none; padding:0; border-radius:0; }}
                 .prov, .warn, .info, .na-box, .concl, .sign {{ break-inside:avoid; }}
                 h2 {{ break-after:avoid; }} tr {{ break-inside:avoid; }} }}
</style></head>
<body><div class="page">
  <header>
    <h1>心臟 MRI 初步建議報告</h1>
    <div class="meta">{meta_line}</div>
  </header>
  {f'<ul class="prov">{prov_html}</ul>' if prov_notes else ''}
  {qc_block}

  <h2>一、檢查資訊</h2>
  <div class="grid">{info_html}</div>

  <h2>二、檢查方法</h2>
  <div class="grid1">{method_html}</div>

  <h2>三、影像發現</h2>
  <h3>3.1 左心室結構與功能</h3>
  {lv_html}
  {basis_lv}
  <h3>3.2 右心室結構與功能</h3>
  {rv_html}
  {basis_rv}
  <h3>3.3 區域分析（AHA 17 節段）</h3>
  {aha_img}
  {reg_html}
  {fig_html}
  {f'<h3>3.5 未評估項目聲明</h3><ul class="na">{na_html}</ul>' if SHOW_NOT_ASSESSED else ''}

  <h2>四、結論</h2>
  {concl_html}

  <h2>五、免責與簽核</h2>
  <div class="sign">
    <div>報告狀態：<span class="status">初步報告（未經判讀醫師簽署）</span></div>
    <div style="margin-top:6px">{e(DISCLAIMER)}</div>
    <div class="sigline"><span>判讀醫師：</span><span>簽署日期：</span></div>
  </div>
</div></body></html>"""


BROWSER_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]


def _find_browser():
    env = os.environ.get("REPORT_PDF_BROWSER")
    if env and os.path.exists(env):
        return env
    for p in BROWSER_CANDIDATES:
        if os.path.exists(p):
            return p
    for name in ("msedge", "google-chrome", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _pdf_via_browser(html_path, pdf_path):
    exe = _find_browser()
    if exe is None:
        return False, "找不到 Edge / Chrome"
    pdf_abs = str(Path(pdf_path).resolve())
    profile = tempfile.mkdtemp(prefix="cmrpdf_")
    cmd = [exe, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
           f"--user-data-dir={profile}", "--no-pdf-header-footer", "--print-to-pdf-no-header",
           f"--print-to-pdf={pdf_abs}", Path(html_path).resolve().as_uri()]
    if os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() == 0:
        cmd.insert(1, "--no-sandbox")
    try:
        if os.path.exists(pdf_abs):
            os.remove(pdf_abs)
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception as ex:
        return False, f"瀏覽器列印失敗（{ex}）"
    finally:
        shutil.rmtree(profile, ignore_errors=True)
    if os.path.exists(pdf_abs) and os.path.getsize(pdf_abs) > 0:
        return True, f"PDF 由瀏覽器列印產生（{os.path.basename(exe)}，版面與 HTML 一致）"
    return False, "瀏覽器未產生 PDF"


CJK_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msjh.ttc", r"C:\Windows\Fonts\msjhl.ttc",
    r"C:\Windows\Fonts\kaiu.ttf", r"C:\Windows\Fonts\mingliu.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
]


def _find_cjk_font():
    return next((p for p in CJK_FONT_CANDIDATES if os.path.exists(p)), None)


def build_pdf(md_text, html_text, pdf_path, html_path=None):
    if html_path and os.path.exists(html_path):
        ok, msg = _pdf_via_browser(html_path, pdf_path)
        if ok:
            return True, msg
    try:
        from weasyprint import HTML
        HTML(string=html_text).write_pdf(pdf_path)
        return True, "PDF 由 weasyprint 產生（版面與 HTML 一致）"
    except Exception:
        pass
    try:
        from fpdf import FPDF, XPos, YPos
        font_path = _find_cjk_font()
        if font_path is None:
            raise RuntimeError("找不到系統中文字型")
        class _PagedPDF(FPDF):
            def footer(self):
                self.set_y(-12)
                self.set_font("cjk", size=8)
                self.cell(0, 6, f"第 {self.page_no()} 頁，共 {{nb}} 頁", align="C")

        pdf = _PagedPDF(format="A4")
        pdf.alias_nb_pages()
        pdf.set_auto_page_break(auto=True, margin=16)
        pdf.add_font("cjk", "", font_path)
        pdf.add_page()

        def line(text, size, h):
            pdf.set_font("cjk", size=size)
            pdf.multi_cell(0, h, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        for s in md_text.split("\n"):
            s = s.rstrip()
            if s.startswith("# "):
                line(s[2:], 17, 10); pdf.ln(2)
            elif s.startswith("## "):
                pdf.ln(2); line(s[3:], 13, 8)
            elif s.startswith("### "):
                pdf.ln(1); line(s[4:], 11.5, 7)
            elif s.startswith("> "):
                line(s[2:], 8.5, 5)
            elif s.startswith("|"):
                cells = [c.strip() for c in s.strip("|").split("|")]
                if set("".join(cells)) <= set("-: "):
                    continue
                line("  ".join(cells), 8.5, 5)
            elif s:
                line(s.replace("**", "").lstrip("- "), 10, 6)
            else:
                pdf.ln(2)
        pdf.output(pdf_path)
        return True, f"PDF 由 fpdf2 產生（字型：{os.path.basename(font_path)}，純文字版）"
    except Exception as ex:
        return False, (f"PDF 未產生（{ex}）。解法擇一：① pip install fpdf2　② pip install weasyprint　"
                       "③ 用瀏覽器開啟 report.html，按 Ctrl+P 選「另存為 PDF」")


def generate_report(classification, metrics, patient, out_dir="output", make_pdf=True, module5_output=None,
                    figures=None, write_files=True):
    """Build the report. Return a dict with report_files, pdf_message and the report.json payload.

    module5_output: None (section 4 has the system summary only), or the dict of cmr.module5.generate.
    figures: {name: data URI} of the pipeline figures (see FIGURE_ORDER).
    write_files=False builds the payload (and module5_input) without writing any file.
    """
    module5_output = module5_output if isinstance(module5_output, dict) else None
    classification = _load(classification)
    metrics_in = _load(metrics)
    patient = _load(patient)
    if "patient" in patient and isinstance(patient["patient"], dict):
        merged = dict(patient["patient"])
        merged.update(patient.get("anthropometrics", {}))
        patient = merged

    age_num = _num(patient.get("age"))
    if age_num is not None and age_num < AGE_MIN:
        raise ValueError(AGE_MIN_MESSAGE)

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    m = derive_metrics(metrics_in, patient)
    qc3 = evaluate_module3_qc(metrics_in)
    rows, status_map = evaluate_metrics(m, patient, qc3)
    findings = collect_findings(status_map)
    regional = evaluate_regional(m, patient, qc3)

    regional_note = None
    if regional is None and not (qc3 and qc3["no_mask"]):
        why = (metrics_in.get("_meta") or {}).get("regional_unavailable")
        regional_note = f"17 節段即時計算失敗（{why}）；不使用預存資料。" if why else None
    coverage = scmr_coverage(patient, m, regional, classification)
    provenance = data_provenance(m, patient, regional)
    not_assessed = list(NOT_IMPLEMENTED) + list(NOT_ACQUIRED)
    if _num(m.get("rv_edv")) is not None and _num(m.get("rv_esv")) is not None:

        not_assessed = [x for x in not_assessed if x[0] != "II.B"]
    if not SHOW_REGIONAL:
        not_assessed.insert(1, ("II.A.2", "區域壁運動（AHA 17 節段）", "本次報告未納入區域分析。"))
    conclusion = make_conclusion(rows, findings, classification, patient, qc3)
    query = make_query_summary(rows, classification, patient, findings)

    ctx = {"patient": patient, "generated_at": generated_at, "rows": rows, "regional": regional, "qc": qc3,
           "figures": figures or {},
           "module5_output": module5_output,
           "regional_note": regional_note,
           "missing_notes": _missing_input_notes(m),
           "not_assessed": not_assessed, "conclusion": conclusion, "coverage": coverage,
           "provenance": provenance, "exam_info": _exam_info(patient, m.get("bsa")),
           "exam_method": _exam_method((metrics_in.get("_meta") or {}).get("segmentation_source"), classification,
                                       patient, qc3)}
    md = build_markdown(ctx)
    html = build_html(ctx)

    paths = {k: os.path.join(out_dir, f"report.{k}") for k in ("md", "html", "json")}
    files = {}
    pdf_message = "未嘗試產生 PDF"
    if write_files:
        os.makedirs(out_dir, exist_ok=True)
        with open(paths["md"], "w", encoding="utf-8") as f:
            f.write(md)
        with open(paths["html"], "w", encoding="utf-8") as f:
            f.write(html)
        files = {"md": paths["md"], "html": paths["html"]}
        if make_pdf:
            pdf_path = os.path.join(out_dir, "report.pdf")
            ok, pdf_message = build_pdf(md, html, pdf_path, html_path=paths["html"])
            if ok:
                files["pdf"] = pdf_path

    payload = {
        "schema_version": "3.0",
        "generated_at": generated_at,
        "retrieval_query": query,
        "clinical_facts": {
            "diagnosis": g(classification, "label"),
            "confidence": g(classification, "confidence"),
            "age": g(patient, "age"), "sex": g(patient, "sex"),
            "history": g(patient, "history"),
            "bsa": m.get("bsa"),
            **{r["key"]: r["value"] for r in rows},
        },
        "metric_status": {r["key"]: r["status"] for r in rows},
        "abnormal_findings": findings,
        "metric_rows": rows,
        "module3_qc": qc3,
        "regional": regional,
        "regional_note": regional_note,

        "classification": {
            "label": g(classification, "label"),
            "decision_status": g(classification, "decision_status", None),
            "top_candidate": g(classification, "top_candidate", None),
            "top_candidate_zh": g(classification, "top_candidate_zh", None),
            "candidate_ranking": g(classification, "candidate_ranking", None),
            "candidate_ranking_zh": g(classification, "candidate_ranking_zh", None),
            "research_scores": g(classification, "research_scores", None),
            "score_semantics": g(classification, "score_semantics", None),
            "review_reasons": g(classification, "review_reasons", None),
            "mask_source": g(classification, "mask_source", None),
            "original_model": g(classification, "original_model", None),
            "model": g(classification, "model", None),
            "source": ((g(classification, "_meta", None) or {}).get("source")
                       if isinstance(g(classification, "_meta", None), dict) else None),
        },
        "not_assessed": [{"scmr": s, "item": i, "text": t} for s, i, t in not_assessed],
        "conclusion": conclusion,
        "scmr_coverage": coverage,
        "data_provenance": provenance,
        "exam_info": [list(x) for x in ctx["exam_info"]],
        "exam_method": [list(x) for x in ctx["exam_method"]],
        "missing_notes": ctx["missing_notes"],
        "report_markdown": md,
    }

    payload["module5_input"] = build_module5_input(patient, m, rows, qc3, regional, payload["classification"],
                                                   findings, query, conclusion)

    if not payload["module5_input"]["assessable"]:
        payload["retrieval_query"] = ""
    if module5_output is not None:
        kept = {k: v for k, v in module5_output.items() if k != "prompt"}  # the prompt is large and not shown
        payload["module5_output"] = json.loads(json.dumps(kept, ensure_ascii=False, default=str))
    payload["pdf_message"] = pdf_message
    if write_files:
        with open(paths["json"], "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        files["json"] = paths["json"]
    return {"report_files": files, "pdf_message": pdf_message, **payload}
