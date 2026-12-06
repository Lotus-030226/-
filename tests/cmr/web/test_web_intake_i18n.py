"""Intake rules and the UI string table: every key exists in both languages and every used key exists."""
from __future__ import annotations

import datetime as dt
import json
import re

import pytest

from cmr.paths import PROJECT_ROOT
from cmr.web.intake import HISTORY_OPTIONS, MESSAGES, IntakeError, validate_intake
from cmr.web.jobs import STEPS

WEB = PROJECT_ROOT / "web"
TODAY = dt.date(2026, 12, 6)
GOOD = {"id": "A1", "name": "林", "sex": "女", "birthdate": "1980-05-01", "bp": "120/80", "hr": "70"}


def _err(form):
    with pytest.raises(IntakeError) as exc:
        validate_intake(form, today=TODAY)
    return exc.value.errors


def test_good_form_gives_the_patient_dict():
    out = validate_intake({**GOOD, "height_cm": "165", "weight_kg": "", "history": "高血壓、吸菸"}, today=TODAY)
    assert out["age"] == 46 and out["height_cm"] == 165.0 and out["weight_kg"] is None
    assert out["history"] == "高血壓、吸菸" and out["indication"] is None and out["exam_date"] == "2026-12-06"


@pytest.mark.parametrize("change,field,key", [
    ({"id": ""}, "id", "id_required"),
    ({"id": "x" * 65}, "id", "id_long"),
    ({"name": ""}, "name", "name_required"),
    ({"name": "x" * 51}, "name", "name_long"),
    ({"sex": "M"}, "sex", "sex_required"),
    ({"birthdate": ""}, "birthdate", "birthdate_required"),
    ({"birthdate": "1980/05/01"}, "birthdate", "birthdate_bad"),
    ({"birthdate": "2027-01-01"}, "birthdate", "birthdate_bad"),
    ({"birthdate": "2008-12-07"}, "birthdate", "age_min"),
    ({"birthdate": "1900-01-01"}, "birthdate", "age_max"),
    ({"height_cm": "20"}, "height_cm", "height_bad"),
    ({"weight_kg": "x"}, "weight_kg", "weight_bad"),
    ({"bp": ""}, "bp", "bp_required"),
    ({"bp": "120-80"}, "bp", "bp_bad"),
    ({"bp": "300/80"}, "bp", "bp_range"),
    ({"bp": "80/90"}, "bp", "bp_order"),
    ({"hr": ""}, "hr", "hr_required"),
    ({"hr": "7.5"}, "hr", "hr_bad"),
    ({"indication": "x" * 101}, "indication", "indication_long"),
    ({"history": "x" * 301}, "history", "history_long"),
    ({"id": "7", "indication": "7 號床複診"}, None, None),  # a one-character MRN is too short to match
    ({"name": "陳大文", "indication": "陳大文胸痛"}, "indication", "identity_in_text"),
    ({"history": "生日 1980/05/01"}, "history", "identity_in_text"),
    ({"history": "19800501 手術"}, "history", "identity_in_text"),
])
def test_field_rules(change, field, key):
    form = {**GOOD, **change}
    if field is None:
        validate_intake(form, today=TODAY)
        return
    errors = _err(form)
    assert errors[field] == key


def test_age_18_today_is_accepted():
    assert validate_intake({**GOOD, "birthdate": "2008-12-06"}, today=TODAY)["age"] == 18


def test_error_texts_never_repeat_the_value():
    errors = IntakeError({"name": "name_long"}).as_json()
    assert errors == {"name": {"key": "name_long", "message": MESSAGES["name_long"]}}


# ---- i18n ---------------------------------------------------------------------------

def _strings() -> dict:
    text = (WEB / "static" / "js" / "i18n.js").read_text(encoding="utf-8")
    m = re.search(r"/\*JSON-START\*/(.*)/\*JSON-END\*/", text, re.S)
    assert m, "the STRINGS block needs its markers"
    return json.loads(m.group(1))


def test_every_key_exists_in_both_languages():
    s = _strings()
    zh, en = s["zh-TW"], s["en"]
    assert set(zh) == set(en), sorted(set(zh) ^ set(en))
    for key in zh:
        assert zh[key].strip() and en[key].strip(), key
        assert set(re.findall(r"\{(\w+)\}", zh[key])) == set(re.findall(r"\{(\w+)\}", en[key])), key


def test_safety_wording_in_both_languages():
    s = _strings()
    assert s["en"]["safety.short"] == "Research prototype, not a medical device. Candidates require physician review."
    assert "非醫療器材" in s["zh-TW"]["safety.short"] and "醫師複核" in s["zh-TW"]["safety.short"]


def test_every_used_key_exists():
    keys = set(_strings()["zh-TW"])
    used: set[str] = set()
    for page in (WEB / "pages").glob("*.html"):
        html = page.read_text(encoding="utf-8")
        used |= set(re.findall(r'data-i18n="([^"]+)"', html))
        for attr in re.findall(r'data-i18n-attr="([^"]+)"', html):
            used |= {pair.split(":")[1].strip() for pair in attr.split(";") if ":" in pair}
    for js in (WEB / "static" / "js").glob("*.js"):
        text = js.read_text(encoding="utf-8")
        used |= set(re.findall(r'\bt\("([a-z0-9_.\-]+)"', text, re.I))
        used |= set(re.findall(r'"((?:err|srv|ss|status|step|m|img|mode|class|seg|hist|theme|lang|k|sec|st|hwsrc|ref)\.[A-Za-z0-9_\-]+)"', text))
    used = {u for u in used if not u.endswith(".")}
    missing = sorted(u for u in used if u not in keys)
    assert not missing, missing


def test_dynamic_key_families_are_complete():
    keys = set(_strings()["zh-TW"])
    from cmr.web.settings import MODES

    expected = {f"step.{s}" for s in STEPS} | {f"err.{k}" for k in MESSAGES} | {f"hist.{h}" for h in HISTORY_OPTIONS}
    expected |= {f"mode.{m}" for m in MODES} | {f"seg.{i}" for i in range(1, 18)}
    expected |= {f"class.{c}" for c in ("NOR", "MINF", "DCM", "HCM", "RV")}
    expected |= {f"srv.{k}" for k in ("bad_format", "bad_mode", "url_not_local", "ack_required", "gemini_key_required",
                                      "model_required", "mode_none_test", "denied", "not_found_path", "http_error",
                                      "timeout", "unreachable", "none_ok", "model_missing", "connected")}
    from cmr.web.report import LV_KEYS, RV_KEYS

    expected |= {f"m.{k}" for k in LV_KEYS + RV_KEYS}
    assert not sorted(expected - keys), sorted(expected - keys)


def test_pages_have_no_hard_coded_text():
    """Visible text comes from i18n.js. Only units and marks may stay in the HTML."""
    allowed = {"*", "cm", "kg", "mmHg", "bpm", "m²", "—"}
    for page in (WEB / "pages").glob("*.html"):
        html = page.read_text(encoding="utf-8")
        body = re.sub(r"<script.*?</script>|<style.*?</style>|<!--.*?-->", " ", html, flags=re.S)
        text = re.sub(r"<[^>]+>", " ", body)
        words = {w for w in text.split() if w}
        assert words <= allowed, (page.name, sorted(words - allowed))
        assert re.search(r'<html lang="zh-TW">', html)
        assert '<script src="/static/js/boot.js"></script>' in html.split("</head>")[0]
        assert "http://" not in html and "https://" not in html  # no CDN
