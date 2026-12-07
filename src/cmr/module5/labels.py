"""Lists the names of the 18 module 4 metric keys, as the metrics labels write them (spec section 3)."""
from __future__ import annotations

# key -> (Chinese name in the metrics labels, abbreviation, extra spellings the model may use)
METRIC_NAMES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "lv_edv": ("左心室舒張末期容積", "LVEDV", ()),
    "lv_edvi": ("LVEDV 指數", "LVEDVI", ("左心室舒張末期容積指數",)),
    "lv_esv": ("左心室收縮末期容積", "LVESV", ()),
    "lv_esvi": ("LVESV 指數", "LVESVI", ("左心室收縮末期容積指數",)),
    "lv_sv": ("左心室每搏輸出量", "LVSV", ("左心室每搏量",)),
    "lv_svi": ("LVSV 指數", "LVSVI", ("左心室每搏輸出量指數",)),
    "lvef": ("左心室射出分率", "LVEF", ("左心室射血分率", "左心室射血分數")),
    "co": ("左心室心輸出量", "LVCO", ("心輸出量",)),
    "ci": ("心臟指數", "LVCI", ("心輸出量指數",)),
    "myocardial_mass": ("左心室心肌質量", "LVM", ("左心室質量", "心肌質量")),
    "mass_index": ("LVM 指數", "LVMI", ("左心室心肌質量指數", "左心室質量指數", "心肌質量指數")),
    "rv_edv": ("右心室舒張末期容積", "RVEDV", ()),
    "rv_edvi": ("RVEDV 指數", "RVEDVI", ("右心室舒張末期容積指數",)),
    "rv_esv": ("右心室收縮末期容積", "RVESV", ()),
    "rv_esvi": ("RVESV 指數", "RVESVI", ("右心室收縮末期容積指數",)),
    "rv_sv": ("右心室每搏輸出量", "RVSV", ("右心室每搏量",)),
    "rv_svi": ("RVSV 指數", "RVSVI", ("右心室每搏輸出量指數",)),
    "rvef": ("右心室射出分率", "RVEF", ("右心室射血分率", "右心室射血分數")),
}


# Lists the unit of each metric key (spec section 3). The check uses it to bind a number to the metric next to it.
METRIC_UNITS: dict[str, str] = {
    "lv_edv": "mL", "lv_esv": "mL", "lv_sv": "mL", "rv_edv": "mL", "rv_esv": "mL", "rv_sv": "mL",
    "lv_edvi": "mL/m²", "lv_esvi": "mL/m²", "lv_svi": "mL/m²", "rv_edvi": "mL/m²", "rv_esvi": "mL/m²",
    "rv_svi": "mL/m²", "lvef": "%", "rvef": "%", "co": "L/min", "ci": "L/min/m²",
    "myocardial_mass": "g", "mass_index": "g/m²",
}

_EN_NAMES: dict[str, tuple[str, ...]] = {
    "lvef": ("left ventricular ejection fraction", "LV ejection fraction", "LV EF", "左室EF", "左室 EF"),
    "rvef": ("right ventricular ejection fraction", "RV ejection fraction", "RV EF", "右室EF", "右室 EF"),
    "lv_edv": ("LV end-diastolic volume", "left ventricular end-diastolic volume"),
    "lv_esv": ("LV end-systolic volume", "left ventricular end-systolic volume"),
    "rv_edv": ("RV end-diastolic volume", "right ventricular end-diastolic volume"),
    "rv_esv": ("RV end-systolic volume", "right ventricular end-systolic volume"),
    "co": ("cardiac output",),
    "ci": ("cardiac index",),
    "myocardial_mass": ("LV mass", "left ventricular mass"),
}


def metric_names(key: str, label: str | None = None) -> tuple[str, ...]:
    """Returns every spelling that counts as a mention of the metric key.

    The result holds Chinese long forms, abbreviations, short forms (左室, 右室) and English names.
    An unknown key falls back to the key itself plus the input label, when given.
    """
    entry = METRIC_NAMES.get(key)
    if entry is None:
        names = [key]
        if label:
            names.append(label)
        return tuple(n for n in names if n)
    zh, abbr, extra = entry
    names = [zh, abbr, *extra, *_EN_NAMES.get(key, ())]
    names += [n.replace("左心室", "左室").replace("右心室", "右室") for n in names if "心室" in n]
    # A label with a space also appears without it.
    names += [n.replace(" ", "") for n in names if " " in n]
    return tuple(dict.fromkeys(names))


# Names of the research candidates (spec section 3, revision 5). Each name carries the English code.
CANDIDATE_ZH: dict[str, str] = {
    "NOR": "正常（NOR）",
    "MINF": "心肌梗塞（MINF）",
    "DCM": "擴張型心肌病變（DCM）",
    "HCM": "肥厚型心肌病變（HCM）",
    "RV": "右心室異常（RV）",
}
# The module also accepts these names.
LEGACY_CANDIDATE_ZH: dict[str, str] = {
    "NOR": "正常",
    "MINF": "心肌梗塞後",
    "DCM": "擴張型心肌病變",
    "HCM": "肥厚型心肌病變",
    "RV": "右心室異常",
}
# Lists every spelling that names a candidate in a text: full name, plain name, short forms and the code.
CANDIDATE_NAMES: dict[str, tuple[str, ...]] = {
    "NOR": ("正常（NOR）", "正常", "NOR"),
    "MINF": ("心肌梗塞（MINF）", "心肌梗塞後", "心肌梗塞", "MINF"),
    "DCM": ("擴張型心肌病變（DCM）", "擴張型心肌病變", "擴張性心肌病變", "DCM"),
    "HCM": ("肥厚型心肌病變（HCM）", "肥厚型心肌病變", "肥厚性心肌病變", "HCM"),
    "RV": ("右心室異常（RV）", "右心室異常", "RV"),
}
