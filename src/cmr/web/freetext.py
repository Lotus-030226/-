"""Identity scan of the indication and history free text before a cloud send (user decision 2026-12-06).

The scan runs only when the AI mode is a cloud mode (Gemini API, or a custom endpoint that is not on this computer).
Local modes keep the intake check of intake.py.
scan_free_text() returns block codes and warning codes. It never returns the matched text, so no identity goes into
a response or a log.

Block codes:
  name       the patient's own name, full or partial (2 CJK characters, or a Latin word of 3 letters or more)
  birthdate  the patient's own birth date in a common form, or its year, or its month and day
  date       any full date or a year with a month (2018-03-05, 107/3/5, 3月5日, 2018年3月, Mar 5, 2018)
  email      an e-mail address
  url        a web address
  phone      a phone number
  id         an ID or record number (letters with 4 or more digits)
  digits     a run of 5 or more digits
  facility   a hospital or clinic name
Warning codes:
  year       a year alone (2018, 2018年, 民國107年). It can stay in the text after the user sees the warning.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

BLOCK_CODES = ("name", "birthdate", "date", "email", "url", "phone", "id", "digits", "facility")
WARN_CODES = ("year",)

_CJK = r"㐀-鿿"
_MONTHS = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
           r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?")

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|org|net|gov|edu|tw|io)(?:\.tw)?\b", re.I)
_DATES = [
    re.compile(r"(?<!\d)\d{2,4}\s*[-/.年]\s*\d{1,2}\s*[-/.月]\s*\d{1,2}(?!\d)"),  # 2018-03-05, 107/3/5, 2018年3月5日
    re.compile(r"(?<!\d)\d{1,2}\s*[-/.]\s*\d{1,2}\s*[-/.]\s*\d{2,4}(?!\d)"),  # 05/03/2018, 3-5-18
    re.compile(r"(?<!\d)\d{1,2}\s*月\s*\d{1,2}\s*[日號号]?"),  # 3月5日
    re.compile(r"(?<!\d)(?:\d{4}|\d{2,3})\s*年\s*\d{1,2}\s*月"),  # 2018年3月, 107年3月
    re.compile(r"(?<!\d)(?:19|20)\d{2}\s*[-/.]\s*(?:0?[1-9]|1[0-2])(?![\d.])"),  # 2018/03, 2018-3
    re.compile(r"(?<!\d)(?:0?[1-9]|1[0-2])\s*/\s*(?:19|20)\d{2}(?!\d)"),  # 03/2018
    re.compile(rf"\b{_MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s*\d{{4}})?", re.I),  # Mar 5, 2018
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTHS}(?:\s+\d{{4}})?\b", re.I),  # 5 March 2018
    re.compile(rf"\b{_MONTHS}\s+(?:of\s+)?(?:19|20)\d{{2}}\b", re.I),  # March 2018
]
_PHONE = [
    re.compile(r"(?<!\d)(?:\+?886[\s-]?|0)9\d{2}[\s-]?\d{3}[\s-]?\d{3}(?!\d)"),  # mobile
    re.compile(r"(?<!\d)(?:\+?886[\s-]?\(?|\(?0)\d{1,2}\)?[\s-]?\d{3,4}[\s-]?\d{4}(?!\d)"),  # landline
    re.compile(r"\+\d{1,3}[\s-]?\d[\d\s-]{6,}\d"),  # other countries
    re.compile(r"(?<![\d.])(?!(?:19|20)\d{2}-)[2-9]\d{2,3}-\d{4}(?![\d.])"),  # local number: 2312-3456
]
_ID = re.compile(r"(?<![A-Za-z])[A-Za-z]{1,5}[-_]?\d{4,}(?!\d)")
_DIGITS = re.compile(r"\d{5,}")
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)|民國\s*\d{2,3}\s*年|(?<!\d)1[01]\d\s*年(?!\s*\d)")

_FACILITY_WORDS = ("醫學中心", "醫院", "診所", "衛生所", "院區", "分院", "總院", "醫療中心", "醫療社團法人", "醫療財團法人")
_FACILITY_KNOWN = ("台大", "臺大", "榮總", "北榮", "中榮", "高榮", "長庚", "馬偕", "三總", "國泰", "新光", "亞東",
                   "慈濟", "奇美", "彰基", "秀傳", "義大", "成大", "高醫", "北醫", "中國附醫", "中山附醫", "萬芳",
                   "雙和", "林口長庚", "和信", "耕莘", "振興", "童綜合", "光田")
_FACILITY_LATIN = re.compile(r"\b(?:NTUH|TVGH|VGH|CGMH|CMUH|KMUH|NCKUH|MMH|TSGH|CSMU|TMUH|SKH)\b")
_FACILITY_EN = re.compile(
    r"\b(?:[A-Z][\w'&.-]*\s+){1,5}(?:Hospital|Clinic|Medical\s+Cent(?:er|re)|Infirmary|Health\s+System)\b"
    r"|\b(?:Hospital|Clinic)\s+of\s+[A-Z]"
)
# A facility word after one of these endings is generic ("曾至醫院急診", "地區醫院"), not a name.
_GENERIC_END = ("地區", "區域", "教學", "社區", "其他", "附近", "當地", "一般", "基層", "大型", "小型", "私人", "公立",
                "外", "他", "本", "該", "某", "各", "大", "小", "的", "之", "至", "到", "於", "在", "赴", "去", "往",
                "轉", "送", "由", "從", "經", "回", "曾", "家", "間", "級")


def _cjk_parts(name: str) -> list[str]:
    """Return the 2-character pieces of the CJK part of a name, and the Latin words of 3 letters or more."""
    out: list[str] = []
    for run in re.findall(rf"[{_CJK}]+", name):
        if len(run) >= 2:
            out += [run[i:i + 2] for i in range(len(run) - 1)]
    out += [w for w in re.findall(r"[A-Za-z]+", name) if len(w) >= 3]
    return out


def _name_hit(text: str, name: str) -> bool:
    name = name.strip()
    if len(name) >= 2 and name.lower() in text.lower():
        return True
    for part in _cjk_parts(name):
        if re.fullmatch(r"[A-Za-z]+", part):
            if re.search(rf"\b{re.escape(part)}\b", text, re.I):
                return True
        elif part in text:
            return True
    return False


def _birth_forms(birthdate: str) -> tuple[list[str], list[re.Pattern[str]]]:
    """Return plain strings and patterns of one birth date (YYYY-MM-DD)."""
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", birthdate.strip())
    if not m:
        return [], []
    y, mo, d = m.groups()
    yi, mi, di = int(y), int(mo), int(d)
    roc = yi - 1911
    plain = [f"{y}{mo}{d}", f"{mo}{d}{y}", f"{d}{mo}{y}"]
    pats = [
        re.compile(rf"(?<!\d){y}(?!\d)"),  # the birth year alone
        re.compile(rf"民國\s*{roc}\s*年") if roc > 0 else None,
        re.compile(rf"(?<!\d)0?{roc}\s*[-/.年]\s*0?{mi}(?!\d)") if roc > 0 else None,
        re.compile(rf"(?<!\d)0?{mi}\s*[-/.月]\s*0?{di}(?!\d)"),  # month and day: 3/15, 03-15, 3月15
        re.compile(rf"(?<!\d)0?{di}\s*[-/.]\s*0?{mi}(?!\d)"),  # day and month: 15/3
    ]
    return plain, [p for p in pats if p is not None]


def _facility_hit(text: str) -> bool:
    if any(k in text for k in _FACILITY_KNOWN) or _FACILITY_LATIN.search(text) or _FACILITY_EN.search(text):
        return True
    for word in _FACILITY_WORDS:
        for m in re.finditer(re.escape(word), text):
            prefix = re.search(rf"[{_CJK}A-Za-z0-9]*$", text[:m.start()]).group(0)
            if not prefix or prefix.endswith(_GENERIC_END):
                continue
            return True
    return False


def scan_free_text(text: str | None, *, name: str = "", birthdate: str = "", mrn: str = "") -> tuple[list[str], list[str]]:
    """Return (block codes, warning codes) for one free-text field. Empty lists mean the text can go."""
    text = (text or "").strip()
    if not text:
        return [], []
    blocks: list[str] = []

    def add(code: str) -> None:
        if code not in blocks:
            blocks.append(code)

    if name and _name_hit(text, name):
        add("name")
    if mrn and len(mrn.strip()) >= 2 and mrn.strip().lower() in text.lower():
        add("id")
    plain, pats = _birth_forms(birthdate)
    if birthdate and (birthdate in text or any(p in text for p in plain) or any(p.search(text) for p in pats)):
        add("birthdate")
    if _EMAIL.search(text):
        add("email")
    if _URL.search(text):
        add("url")
    rest = _EMAIL.sub(" ", _URL.sub(" ", text))
    if any(p.search(rest) for p in _DATES):
        add("date")
    if any(p.search(rest) for p in _PHONE):
        add("phone")
    if _ID.search(rest):
        add("id")
    if _DIGITS.search(rest):
        add("digits")
    if _facility_hit(text):
        add("facility")
    dated = "date" in blocks or "birthdate" in blocks
    warns = ["year"] if not dated and _YEAR.search(rest) else []
    return [c for c in BLOCK_CODES if c in blocks], warns


FREE_TEXT_FIELDS = ("indication", "history")
MSG_IDENTITY = "自由文字疑似含有身分資訊（姓名、日期、電話、編號或院所名稱），請修改此欄位"
MSG_YEAR = "此欄位含有年份；送出後年份會傳送到雲端服務。確認無誤請再按一次送出"
NOTE_BLOCKED = "結論與建議未產生：自由文字疑似含有身分資訊（欄位：{fields}），未送出到雲端。"
NOTE_NO_CONSENT = "未勾選同意，檢查適應症與病史未送出到雲端；結論與建議未使用這兩個欄位。"
FIELD_LABELS = {"indication": "檢查適應症", "history": "病史"}


def _who(intake: Mapping[str, Any]) -> dict[str, str]:
    return {"name": str(intake.get("name") or ""), "birthdate": str(intake.get("birthdate") or ""),
            "mrn": str(intake.get("id") or "")}


def cloud_gate(intake: dict[str, Any], form: Mapping[str, Any], cloud: bool) -> dict[str, Any] | None:
    """Check the free text of one intake for a cloud mode. Set intake["cloud_consent"]. Return an error body or None.

    Local modes keep the current behavior. In a cloud mode, the free text goes only with consent and a clean scan.
    """
    consent = bool(cloud) and str(form.get("cloud_consent") or "") == "1"
    intake["cloud_consent"] = consent
    if not consent:
        return None  # local mode, or no consent: the free text is not sent to the cloud
    fields: dict[str, Any] = {}
    year: dict[str, Any] = {}
    for name in FREE_TEXT_FIELDS:
        blocks, warns = scan_free_text(intake.get(name), **_who(intake))
        if blocks:
            fields[name] = {"key": "free_text_identity", "message": MSG_IDENTITY, "reasons": blocks}
        elif warns:
            year[name] = {"key": "free_text_year", "message": MSG_YEAR, "reasons": warns}
    if fields:
        return {"code": "BAD_INPUT", "message": "表單有欄位需要修正", "fields": {**fields, **year}}
    if year and str(form.get("year_ack") or "") != "1":
        return {"code": "CONFIRM_YEAR", "message": "請確認年份可以傳送到雲端服務", "fields": year}
    return None


def cloud_input(module5_input: dict[str, Any], intake: Mapping[str, Any], consent: bool) -> tuple[dict[str, Any], str | None, str | None]:
    """Return (module 5 input, skip note, extra note) for a cloud send. This is the last check before the send.

    Without consent the free text is removed. With consent the scan runs again; a hit gives a skip note.
    """
    patient = dict(module5_input.get("patient") or {})
    present = [n for n in FREE_TEXT_FIELDS if str(patient.get(n) or "").strip()]
    if not present:
        return module5_input, None, None
    if not consent:
        for name in FREE_TEXT_FIELDS:
            patient[name] = None
        return {**module5_input, "patient": patient}, None, NOTE_NO_CONSENT
    hit = [n for n in present if scan_free_text(patient.get(n), **_who(intake))[0]]
    if hit:
        return module5_input, NOTE_BLOCKED.format(fields="、".join(FIELD_LABELS[n] for n in hit)), None
    return module5_input, None, None
