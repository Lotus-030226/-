"""Identity scan of free text before a cloud send: a table of pass and block examples in zh and en."""
from __future__ import annotations

import pytest

from cmr.web.freetext import scan_free_text

WHO = {"name": "王小明", "birthdate": "1956-03-15", "mrn": "MRN-2024-0001"}
WHO_EN = {"name": "John Smith", "birthdate": "1956-03-15", "mrn": "A123"}

PASS = [
    "胸悶三個月，疑似心肌病變",
    "EF 35%，評估心肌纖維化",
    "高血壓、糖尿病；吸菸 20 包年",
    "高血壓10年，規則服藥",
    "曾至醫院急診，懷疑心肌炎",
    "於地區醫院追蹤，T1 mapping 延遲顯影評估",
    "BP 138/85, HR 72, LVEF 45%",
    "Chest pain for 3 weeks, rule out myocarditis",
    "Known HCM, septum 18 mm, V6 changes on ECG",
    "Seen at a local hospital for dyspnea",
    "NT-proBNP 1500 pg/mL, T1=1250ms",
    "",
]

BLOCK = [
    ("王小明胸痛", "name"),
    ("小明自述胸悶", "name"),
    ("Mr. Smith has chest pain", "name"),
    ("born 1956-03-15", "birthdate"),
    ("生日3月15日", "birthdate"),
    ("民國45年出生", "birthdate"),
    ("2023-05-02 心導管檢查", "date"),
    ("112/5/2 心導管", "date"),
    ("2023年5月2日住院", "date"),
    ("2023年5月開始喘", "date"),
    ("5月2日胸痛", "date"),
    ("cath on May 2, 2023", "date"),
    ("onset 2 March 2023", "date"),
    ("since March 2023", "date"),
    ("onset 05/02/2023", "date"),
    ("聯絡 abc@example.com", "email"),
    ("see https://example.org/x", "url"),
    ("電話 0912-345-678", "phone"),
    ("call +886 912 345 678", "phone"),
    ("家電 (02)2312-3456", "phone"),
    ("病歷號 A123456789", "id"),
    ("chart no MRN12345", "id"),
    ("編號 1234567", "digits"),
    ("於台大醫院開刀", "facility"),
    ("彰化基督教醫院轉介", "facility"),
    ("北榮追蹤", "facility"),
    ("referred from Mayo Clinic", "facility"),
    ("followed at Taipei Veterans General Hospital", "facility"),
    ("NTUH referral", "facility"),
]


@pytest.mark.parametrize("text", PASS)
def test_clinical_text_passes(text):
    assert scan_free_text(text, **WHO) == ([], [])
    assert scan_free_text(text, **WHO_EN) == ([], [])


@pytest.mark.parametrize("text, code", BLOCK)
def test_identity_like_text_is_blocked(text, code):
    who = WHO_EN if "Smith" in text else WHO
    blocks, _ = scan_free_text(text, **who)
    assert code in blocks, blocks


@pytest.mark.parametrize("text", ["2018 年冠狀動脈繞道手術", "CABG in 2018", "民國107年置放支架"])
def test_year_alone_is_only_a_warning(text):
    assert scan_free_text(text, **WHO) == ([], ["year"])


def test_codes_never_carry_the_text():
    blocks, warns = scan_free_text("王小明 0912-345-678", **WHO)
    assert all(c.isascii() and c.isalpha() for c in blocks + warns)
