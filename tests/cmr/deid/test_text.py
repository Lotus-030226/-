"""Tests text, CSV, TSV, and JSON de-identification."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from cmr.deid.text import (
    check_json_file,
    check_table_file,
    check_text_file,
    deid_json_file,
    deid_table_file,
    deid_text_file,
)
from cmr.deid.tokens import TokenStore


def test_text_patterns_labels_and_dict(tmp_path: Path) -> None:
    """Replaces Taiwan ID, phones, email, URL, IP, dates, MRN, labels, and dict names."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "note.txt"
    dst = tmp_path / "out.txt"
    src.write_text(
        "\n".join(
            [
                "姓名: 王小明",
                "Name: Jane Sample",
                "聯絡人: 李小華",
                "ID: A123456789 (bad checksum A123456780)",
                "Phone: 0912-345-678 / (02) 2312-3456 / +886-912-345-678 / +1-555-234-5678",
                "Email: jane.sample@hospital.example.org",
                "URL: https://portal.example.org/case/42",
                "IP: 192.168.10.25",
                "Dates: 2026-12-02, 2026/05/14, 115/12/02, 民國115年12月2日",
                "MRN: 88776655, LVEF: 58.123456, ratio: 0.987654",
                "Repeat mention: Jane Sample and 88776655 and DictPerson",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    counts = deid_text_file(src, dst, store, name_dict=["DictPerson", "Jane Sample"])
    assert counts["taiwan_id"] == 1
    assert counts["phone"] >= 4
    assert counts["email"] == 1
    assert counts["url"] == 1
    assert counts["ip"] == 1
    assert counts["date"] == 4
    # Counts two MRN mentions plus the digit run inside the bad-checksum id.
    assert counts["mrn"] == 3
    assert counts["name"] >= 4

    out_text = dst.read_text(encoding="utf-8")
    for secret in (
        "王小明",
        "Jane Sample",
        "李小華",
        "DictPerson",
        "A123456789",
        "0912-345-678",
        "2312-3456",
        "555-234-5678",
        "jane.sample@hospital.example.org",
        "https://portal.example.org",
        "192.168.10.25",
        "2026-12-02",
        "2026/05/14",
        "115/12/02",
        "民國115年12月2日",
        "88776655",
    ):
        assert secret not in out_text

    # Checks that decimals are not medical record numbers.
    assert "58.123456" in out_text
    assert "0.987654" in out_text

    # Checks that the same value gives the same token in every occurrence.
    mrn_tok = store.tokenize("88776655", "id")
    assert out_text.count(mrn_tok) == 2

    # Checks that the second scan finds zero remaining hits.
    assert check_text_file(dst, name_dict=["DictPerson", "Jane Sample"]) == {}


def test_csv_keeps_shape_and_scrubs_cells(tmp_path: Path) -> None:
    """Keeps CSV row and column counts while replacing personal cells."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "cohort.csv"
    dst = tmp_path / "out.csv"
    src.write_text(
        "Name,PatientID,Phone,Email,Date,LVEF,Notes\n"
        "Jane Sample,88776655,0912-345-678,jane@example.org,2026-01-15,59.123456,病人: Jane Sample\n"
        "Bob Test,11223344,+1-555-333-4444,bob@example.org,115/02/20,42.5,No personal text\n",
        encoding="utf-8",
    )

    assert check_table_file(src, delimiter=",") != {}
    counts = deid_table_file(src, dst, store, delimiter=",", name_dict=["Jane Sample"])
    assert counts["name"] >= 2
    assert counts["id"] == 2

    rows = list(csv.reader(io.StringIO(dst.read_text(encoding="utf-8"))))
    assert len(rows) == 3
    assert all(len(row) == 7 for row in rows)
    assert rows[1][5] == "59.123456"
    assert rows[1][0] == store.tokenize("Jane Sample", "name")
    assert rows[1][1] == store.tokenize("88776655", "id")
    assert check_table_file(dst, delimiter=",", name_dict=["Jane Sample"]) == {}


def test_json_scrubs_values_and_personal_keys(tmp_path: Path) -> None:
    """Scrubs JSON string values and values stored under personal-field keys."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "case.json"
    dst = tmp_path / "out.json"
    payload = {
        "patient_name": "Jane Sample",
        "mrn": 88776655,
        "contact": {"email": "jane@example.org", "phone": "0912345678"},
        "metrics": {"lvef": 60.123456, "note": "Exam on 2026-03-04 for Jane Sample"},
    }
    src.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    assert check_json_file(src) != {}
    deid_json_file(src, dst, store, name_dict=["Jane Sample"])
    cleaned = json.loads(dst.read_text(encoding="utf-8"))

    assert cleaned["patient_name"] == store.tokenize("Jane Sample", "name")
    assert cleaned["mrn"] == store.tokenize("88776655", "id")
    assert cleaned["metrics"]["lvef"] == 60.123456
    assert "Jane Sample" not in dst.read_text(encoding="utf-8")
    assert check_json_file(dst, name_dict=["Jane Sample"]) == {}


def test_bom_csv_header_is_recognized(tmp_path: Path) -> None:
    """Checks that a UTF-8 BOM before the header does not hide the name column."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "bom.csv"
    dst = tmp_path / "out.csv"
    src.write_bytes("name,score\nBomPerson Lee,3\n".encode("utf-8-sig"))

    assert check_table_file(src, delimiter=",").get("name") == 1
    deid_table_file(src, dst, store, delimiter=",")
    out = dst.read_text(encoding="utf-8")
    assert "BomPerson" not in out
    assert not out.startswith("﻿")
    assert check_table_file(dst, delimiter=",") == {}


def test_bom_json_and_text_are_read(tmp_path: Path) -> None:
    """Checks that BOM JSON and BOM text files are read, not failed."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src_json = tmp_path / "bom.json"
    src_json.write_bytes(json.dumps({"name": "Bom Json"}).encode("utf-8-sig"))
    deid_json_file(src_json, tmp_path / "out.json", store)
    assert "Bom Json" not in (tmp_path / "out.json").read_text(encoding="utf-8")
    src_txt = tmp_path / "bom.txt"
    src_txt.write_bytes("Name: Bom Text\n".encode("utf-8-sig"))
    deid_text_file(src_txt, tmp_path / "out.txt", store)
    assert "Bom Text" not in (tmp_path / "out.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("病歷號 12345678.", "12345678"),
        ("MRN 87654321。", "87654321"),
        ("chart 99887766.", "99887766"),
        ("Patient ID: AB1234", "AB1234"),
        ("ID: X12-77", "X12-77"),
        ("MRN: Q998877Z", "Q998877Z"),
        ("病歷號: C0012345", "C0012345"),
        ("身分證: a123456789", "a123456789"),
        ("lower case id a123456789 here", "a123456789"),
        ("Exam 2023.03.04 done", "2023.03.04"),
        ("Exam 20230304 done", "20230304"),
        ("Seen on March 4, 2023.", "March 4, 2023"),
        ("Seen on 4 March 2023.", "4 March 2023"),
        ("Seen on 04-Mar-2023.", "04-Mar-2023"),
        ("Seen on Sep 15 2022", "Sep 15 2022"),
    ],
)
def test_review_patterns_are_replaced_and_detected(tmp_path: Path, text: str, secret: str) -> None:
    """Checks that the scrub replaces an MRN before a full stop, date forms, and short labelled ids."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "in.txt"
    dst = tmp_path / "out.txt"
    src.write_text(text + "\n", encoding="utf-8")
    assert check_text_file(src) != {}
    deid_text_file(src, dst, store)
    out = dst.read_text(encoding="utf-8")
    assert secret not in out
    assert check_text_file(dst) == {}


def test_decimals_and_invalid_compact_dates_stay(tmp_path: Path) -> None:
    """Checks that decimals and digit runs that are no date stay as they are."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "in.txt"
    dst = tmp_path / "out.txt"
    src.write_text("LVEF 58.123456 and 1.5 mm, ratio 0.987654.\n", encoding="utf-8")
    deid_text_file(src, dst, store)
    out = dst.read_text(encoding="utf-8")
    assert "58.123456" in out and "0.987654" in out


def test_json_personal_key_with_list_value(tmp_path: Path) -> None:
    """Checks that every string in a list under a personal key gets a token."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "list.json"
    dst = tmp_path / "out.json"
    src.write_text(
        json.dumps({"name": ["Wang", "Lin Mei"], "mrn": [12, "A99"], "lvef": [0.5]}),
        encoding="utf-8",
    )
    assert check_json_file(src).get("name") == 2
    deid_json_file(src, dst, store)
    cleaned = json.loads(dst.read_text(encoding="utf-8"))
    assert cleaned["name"] == [store.tokenize("Wang", "name"), store.tokenize("Lin Mei", "name")]
    assert cleaned["mrn"] == [store.tokenize("12", "id"), store.tokenize("A99", "id")]
    assert cleaned["lvef"] == [0.5]
    assert check_json_file(dst) == {}


def test_name_inside_email_and_url_does_not_hide_them(tmp_path: Path) -> None:
    """Checks that a dictionary name inside an e-mail or URL does not save the domain."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "in.txt"
    dst = tmp_path / "out.txt"
    src.write_text(
        "Mail alice@ntuh.gov.tw or see https://ntuh.gov.tw/cases/Alice/report today.\n",
        encoding="utf-8",
    )
    deid_text_file(src, dst, store, name_dict=["Alice"])
    out = dst.read_text(encoding="utf-8")
    assert "ntuh.gov.tw" not in out
    assert check_text_file(dst, name_dict=["Alice"]) == {}


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("Mail NM_0123456789ab@ntuh.gov.tw", "email"),
        ("See https://ntuh.gov.tw/NM_0123456789ab/report", "url"),
        ("Name: NM_0123456789ab Lee", "name"),
    ],
)
def test_check_reports_text_next_to_a_token(text: str, key: str) -> None:
    """Checks that a token inside a longer match does not hide the rest of the match."""
    from cmr.deid.text import check_string

    assert check_string(text).get(key, 0) >= 1


def test_fullwidth_punctuation_ends_a_label_value(tmp_path: Path) -> None:
    """Checks that "姓名：王小明，電話：..." finds the name, also later in the text."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "in.txt"
    dst = tmp_path / "out.txt"
    src.write_text("姓名：王小明，電話：0912345678\n後來王小明回診。\n姓名：李大同電話：0922333444\n", encoding="utf-8")
    deid_text_file(src, dst, store)
    out = dst.read_text(encoding="utf-8")
    assert "王小明" not in out
    assert "李大同" not in out
    assert out.count(store.tokenize("王小明", "name")) == 2
    assert check_text_file(dst) == {}


def test_lowercase_taiwan_id_cell_gets_the_same_token(tmp_path: Path) -> None:
    """Checks that a lower-case id in a CSV cell gives the text token."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "in.csv"
    dst = tmp_path / "out.csv"
    src.write_text("national_id,score\na123456789,1\n", encoding="utf-8")
    deid_table_file(src, dst, store, delimiter=",")
    rows = list(csv.reader(io.StringIO(dst.read_text(encoding="utf-8"))))
    assert rows[1][0] == store.tokenize("A123456789", "taiwan_id")




@pytest.mark.parametrize(
    ("line", "name"),
    [
        ("姓名：李大同電話：0922333444", "李大同"),
        ("姓名：王小明 電話：0912345678", "王小明"),
        ("姓名：陳美玲聯絡電話：0933111222", "陳美玲"),
        ("姓名：林志明身分證字號：A123456789", "林志明"),
        ("Name: Jane Sample Patient ID: AB1234", "Jane Sample"),
        ("Name: Bob Stone Chart No: 7788", "Bob Stone"),
        ("Patient Name: Amy Lin Patient ID: X12-77", "Amy Lin"),
    ],
)
def test_label_value_stops_at_next_label_and_later_mentions_go(
    tmp_path: Path, line: str, name: str
) -> None:
    """Checks that the next label ends the name, so later mentions of the name also go."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "in.txt"
    dst = tmp_path / "out.txt"
    src.write_text(f"{line}\n後續追蹤：{name} 回診。\nFollow-up for {name} done.\n", encoding="utf-8")
    deid_text_file(src, dst, store)
    out = dst.read_text(encoding="utf-8")
    assert name not in out
    assert out.count(store.tokenize(name, "name")) == 3
    assert check_text_file(dst) == {}


def test_international_phone_right_after_cjk_text(tmp_path: Path) -> None:
    """Checks that "+886-..." right after a Chinese character is replaced and found."""
    from cmr.deid.text import check_string

    text = "請撥+886-912-345-678聯絡"
    assert check_string(text).get("phone") == 1
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "in.txt"
    dst = tmp_path / "out.txt"
    src.write_text(text + "\n", encoding="utf-8")
    deid_text_file(src, dst, store)
    assert "912-345-678" not in dst.read_text(encoding="utf-8")
    assert check_text_file(dst) == {}




@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("姓名：王小明 性別：男 年齡：45\n王小明今日回診\n", "王小明"),
        ("姓名：李大同性別：男\n李大同今日回診\n", "李大同"),
        ("Name: Jane Sample Age: 45\nJane Sample came back.\n", "Jane Sample"),
        ("Name: Amy Lin Sex: F Weight: 50\nAmy Lin came back.\n", "Amy Lin"),
    ],
)
def test_any_next_label_ends_the_name(tmp_path: Path, text: str, name: str) -> None:
    """Checks that an unknown next label (性別, 年齡, Age, Sex) also ends the name."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "in.txt"
    dst = tmp_path / "out.txt"
    src.write_text(text, encoding="utf-8")
    deid_text_file(src, dst, store)
    out = dst.read_text(encoding="utf-8")
    assert name not in out
    assert out.count(store.tokenize(name, "name")) == 2
    assert check_text_file(dst) == {}


def test_personal_field_names_that_contain_a_personal_word(tmp_path: Path) -> None:
    """Checks that 病患姓名, 患者姓名, pt_name and the labels 病患：/患者： are personal."""
    from cmr.deid.rules import classify_personal_field

    for key in ("病患姓名", "患者姓名", "pt_name", "patient_full_name", "病歷號碼_new", "聯絡手機"):
        assert classify_personal_field(key) is not None, key
    for key in ("file_name", "SeriesName", "lvef", "score", "n_name"):
        assert classify_personal_field(key) is None, key

    store = TokenStore(private_dir=tmp_path / "priv")
    csv_src = tmp_path / "in.csv"
    csv_src.write_text("病患姓名,患者姓名,lvef\n王大明,陳小華,55\n", encoding="utf-8")
    deid_table_file(csv_src, tmp_path / "out.csv", store, delimiter=",")
    out_csv = (tmp_path / "out.csv").read_text(encoding="utf-8")
    assert "王大明" not in out_csv and "陳小華" not in out_csv
    json_src = tmp_path / "in.json"
    json_src.write_text(json.dumps({"pt_name": "Jane Roe", "note": "病患：林美麗"}), encoding="utf-8")
    deid_json_file(json_src, tmp_path / "out.json", store)
    out_json = (tmp_path / "out.json").read_text(encoding="utf-8")
    assert "Jane Roe" not in out_json and "林美麗" not in out_json
    assert check_json_file(tmp_path / "out.json") == {}


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("檢查日 112年3月4日 完成", "112年3月4日"),
        ("回診 99 年 12 月 1 日", "99 年 12 月 1 日"),
        ("Call 0912.345.678 now", "0912.345.678"),
        ("Call 886-912-345-678 now", "912-345-678"),
        ("電話０９１２３４５６７８", "０９１２３４５６７８"),
        ("電話＋８８６－９１２－３４５－６７８", "９１２－３４５－６７８"),
        ("住址：台北市中正區仁愛路1號", "仁愛路1號"),
        ("主治醫師：陳大文\n請找陳大文", "陳大文"),
    ],
)
def test_review4_dates_phones_and_labels(tmp_path: Path, text: str, secret: str) -> None:
    """Checks that the scrub replaces Taiwan year dates, phone variants, and address and physician labels."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "in.txt"
    dst = tmp_path / "out.txt"
    src.write_text(text + "\n", encoding="utf-8")
    assert check_text_file(src) != {}
    deid_text_file(src, dst, store)
    assert secret not in dst.read_text(encoding="utf-8")
    assert check_text_file(dst) == {}


def test_markdown_table_rows_and_columns(tmp_path: Path) -> None:
    """Checks that Markdown label rows and name columns are replaced."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "in.md"
    dst = tmp_path / "out.md"
    src.write_text(
        "| 姓名 | 王小明 |\n| 年齡 | 45 |\n\n| 病患姓名 | LVEF |\n|---|---|\n| 林美麗 | 55 |\n\n王小明與林美麗\n",
        encoding="utf-8",
    )
    assert check_text_file(src).get("name", 0) >= 2
    deid_text_file(src, dst, store)
    out = dst.read_text(encoding="utf-8")
    assert "王小明" not in out and "林美麗" not in out
    assert "| 45 |" in out and "| 55 |" in out
    assert check_text_file(dst) == {}




@pytest.mark.parametrize(
    "key",
    [
        "patientname", "PATIENTNAME", "fullname", "patientid", "PATIENTID", "名字", "病患名稱",
        "主治醫師", "檢查醫師", "referringPhysician", "Telephone No",
    ],
)
def test_compact_and_synonym_headers_are_personal(tmp_path: Path, key: str) -> None:
    """Checks that compact, upper-case, and synonym headers are personal columns and keys."""
    from cmr.deid.rules import classify_personal_field

    assert classify_personal_field(key) is not None
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "in.csv"
    src.write_text(f'"{key}",lvef\nSecretValue Q,55\n', encoding="utf-8")
    deid_table_file(src, tmp_path / "out.csv", store, delimiter=",")
    assert "SecretValue Q" not in (tmp_path / "out.csv").read_text(encoding="utf-8")
    json_src = tmp_path / "in.json"
    json_src.write_text(json.dumps({key: "SecretValue Q"}), encoding="utf-8")
    deid_json_file(json_src, tmp_path / "out.json", store)
    assert "SecretValue Q" not in (tmp_path / "out.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("key", ["SeriesName", "file_name", "studyid", "藥物名稱", "protocolName"])
def test_technical_headers_stay_non_personal(key: str) -> None:
    """Checks that technical name and id headers are not personal columns."""
    from cmr.deid.rules import classify_personal_field

    assert classify_personal_field(key) is None


@pytest.mark.parametrize(
    ("text", "name", "kept"),
    [
        ("病人：王小明 男 45歲\n王小明今天回診\n", "王小明", "男 45歲"),
        ("Patient Name: John Smith. He came back.\nLater John Smith called.\n", "John Smith", "He came back"),
        ("主治醫師：林志明醫師\n林志明說明病情\n", "林志明", "醫師"),
        ("Name: Dr. Alan Brook\nAlan Brook signed.\n", "Alan Brook", "Dr."),
    ],
)
def test_label_value_name_part_is_used(tmp_path: Path, text: str, name: str, kept: str) -> None:
    """Checks that the name ends at a space (CJK), a full stop, or a title."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "in.txt"
    dst = tmp_path / "out.txt"
    src.write_text(text, encoding="utf-8")
    deid_text_file(src, dst, store)
    out = dst.read_text(encoding="utf-8")
    assert name not in out
    assert kept in out
    assert out.count(store.tokenize(name, "name")) == 2
    assert check_text_file(dst) == {}


def test_technical_name_label_is_not_a_person(tmp_path: Path) -> None:
    """Checks that "series name: SAX" is not a person name."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "in.txt"
    dst = tmp_path / "out.txt"
    src.write_text("series name: SAX\nname: SAX\n", encoding="utf-8")
    deid_text_file(src, dst, store)
    out = dst.read_text(encoding="utf-8")
    assert out.startswith("series name: SAX\n")


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("檢查 112年03月04號 完成", "112年03月04號"),
        ("檢查 112.3.4 完成", "112.3.4"),
        ("seen 04.03.2023 ok", "04.03.2023"),
        ("seen 3/4/23 ok", "3/4/23"),
        ("民國112年3月4號回診", "112年3月4號"),
    ],
)
def test_review5_date_forms(tmp_path: Path, text: str, secret: str) -> None:
    """Checks that the scrub replaces 號 as day mark, dotted Minguo, day-first dots, and two-digit years."""
    store = TokenStore(private_dir=tmp_path / "priv")
    src = tmp_path / "in.txt"
    dst = tmp_path / "out.txt"
    src.write_text(text + "\n", encoding="utf-8")
    assert check_text_file(src).get("date", 0) >= 1
    deid_text_file(src, dst, store)
    assert secret not in dst.read_text(encoding="utf-8")
    assert check_text_file(dst) == {}
