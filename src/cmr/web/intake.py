"""Intake form validation. The rules are the same as in the browser (web/static/js/intake.js).

Each error has the field name and a message key (i18n) plus a Traditional Chinese text. Error texts never repeat the
value that the user typed, so no identity goes into a response or a log.
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Any, Mapping

HISTORY_OPTIONS = ("高血壓", "糖尿病", "高血脂", "冠心病", "心肌梗塞病史", "心律不整", "慢性腎病", "吸菸", "家族心臟病史")
AGE_MIN, AGE_MAX = 18, 120
NAME_MAX, ID_MAX, INDICATION_MAX, HISTORY_MAX = 50, 64, 100, 300
BP_RE = re.compile(r"^(\d{2,3})/(\d{2,3})$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

MESSAGES = {
    "id_required": "病歷號為必填",
    "id_long": f"病歷號最多 {ID_MAX} 字",
    "name_required": "姓名為必填",
    "name_long": f"姓名需為 1–{NAME_MAX} 字",
    "sex_required": "請選擇生理性別",
    "birthdate_required": "出生日期為必填",
    "birthdate_bad": "出生日期格式需為 YYYY-MM-DD，且不可晚於今天",
    "age_min": "本系統限 18 歲以上成人使用（依民法第 12 條成年年齡），未滿 18 歲不產生報告。",
    "age_max": f"依出生日期計算的年齡需為 {AGE_MIN}–{AGE_MAX} 歲",
    "height_bad": "身高需介於 50–250 cm",
    "weight_bad": "體重需介於 10–300 kg",
    "bp_required": "血壓為必填，格式為「收縮/舒張」，例如 138/85",
    "bp_bad": "血壓格式需為「收縮/舒張」，例如 138/85",
    "bp_range": "血壓數值超出合理範圍（收縮壓 60–260、舒張壓 30–160 mmHg）",
    "bp_order": "收縮壓必須大於舒張壓",
    "hr_required": "心率為必填（20–250 bpm）",
    "hr_bad": "心率需為 20–250 bpm 的整數",
    "indication_long": f"檢查適應症需為 1–{INDICATION_MAX} 字的文字",
    "history_long": f"既往病史最多 {HISTORY_MAX} 字，包含勾選項目與補充說明",
    "identity_in_text": "請勿在檢查適應症或病史中填寫姓名、病歷號或出生日期",
}


class IntakeError(ValueError):
    """Field errors of the intake form: {field: message key}."""

    def __init__(self, errors: dict[str, str]) -> None:
        super().__init__("BAD_INPUT")
        self.errors = errors

    def as_json(self) -> dict[str, Any]:
        return {name: {"key": key, "message": MESSAGES[key]} for name, key in self.errors.items()}


def calc_age(birth: dt.date, ref: dt.date) -> int:
    """Returns the age in full years on the reference date."""
    return ref.year - birth.year - ((ref.month, ref.day) < (birth.month, birth.day))


def _text(form: Mapping[str, Any], name: str) -> str:
    return str(form.get(name) or "").strip()


def _number(raw: str, low: float, high: float) -> float | None:
    try:
        val = float(raw)
    except ValueError:
        return None
    return round(val, 1) if low <= val <= high else None


def _identity_forms(mrn: str, name: str, birth: str) -> list[str]:
    """Returns identity strings that must not appear in free text (birth date in common forms)."""
    out = [x for x in (mrn, name) if len(x) >= 2]
    if DATE_RE.fullmatch(birth):
        y, m, d = birth.split("-")
        out += [birth, f"{y}/{m}/{d}", f"{y}{m}{d}", f"{y}.{m}.{d}", f"{int(y)}/{int(m)}/{int(d)}"]
    return out


def validate_intake(form: Mapping[str, Any], *, today: dt.date | None = None) -> dict[str, Any]:
    """Returns the clean patient dict, or raises IntakeError with one message key per bad field."""
    today = today or dt.date.today()
    err: dict[str, str] = {}
    mrn, name, sex = _text(form, "id"), _text(form, "name"), _text(form, "sex")
    birth = _text(form, "birthdate")
    if not mrn:
        err["id"] = "id_required"
    elif len(mrn) > ID_MAX:
        err["id"] = "id_long"
    if not name:
        err["name"] = "name_required"
    elif len(name) > NAME_MAX:
        err["name"] = "name_long"
    if sex not in ("男", "女"):
        err["sex"] = "sex_required"
    age = None
    if not birth:
        err["birthdate"] = "birthdate_required"
    else:
        try:
            if not DATE_RE.fullmatch(birth):
                raise ValueError
            bdate = dt.date.fromisoformat(birth)
            if bdate > today:
                raise ValueError
            age = calc_age(bdate, today)
            if age < AGE_MIN:
                err["birthdate"] = "age_min"
            elif age > AGE_MAX:
                err["birthdate"] = "age_max"
        except ValueError:
            err["birthdate"] = "birthdate_bad"
    height = weight = None
    if _text(form, "height_cm"):
        height = _number(_text(form, "height_cm"), 50, 250)
        if height is None:
            err["height_cm"] = "height_bad"
    if _text(form, "weight_kg"):
        weight = _number(_text(form, "weight_kg"), 10, 300)
        if weight is None:
            err["weight_kg"] = "weight_bad"
    bp = _text(form, "bp")
    if not bp:
        err["bp"] = "bp_required"
    elif not BP_RE.fullmatch(bp):
        err["bp"] = "bp_bad"
    else:
        sys_, dia = (int(x) for x in BP_RE.fullmatch(bp).groups())
        if not (60 <= sys_ <= 260 and 30 <= dia <= 160):
            err["bp"] = "bp_range"
        elif sys_ <= dia:
            err["bp"] = "bp_order"
    hr_raw, hr = _text(form, "hr"), None
    if not hr_raw:
        err["hr"] = "hr_required"
    elif not re.fullmatch(r"\d{2,3}", hr_raw) or not 20 <= int(hr_raw) <= 250:
        err["hr"] = "hr_bad"
    else:
        hr = int(hr_raw)
    indication = _text(form, "indication")
    if len(indication) > INDICATION_MAX:
        err["indication"] = "indication_long"
    history = _text(form, "history")
    if len(history) > HISTORY_MAX:
        err["history"] = "history_long"
    forms = _identity_forms(mrn, name, birth)
    for field, text in (("indication", indication), ("history", history)):
        if field not in err and text and any(f in text for f in forms):
            err[field] = "identity_in_text"
    if err:
        raise IntakeError(err)
    return {
        "id": mrn, "name": name, "birthdate": birth, "age": age, "sex": sex,
        "height_cm": height, "weight_kg": weight, "bp": bp, "hr": hr,
        "indication": indication or None, "history": history or None, "exam_date": today.isoformat(),
    }
