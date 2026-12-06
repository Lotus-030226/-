"""Readable restructuring of the module 5 text: marks change, words and numbers do not."""
from __future__ import annotations

import pytest

from cmr.web.readable import restructure, to_markdown

TEXT = """結論
針對胸悶評估，左心室舒張末期容積 LVEDV 為 296.0 mL（參考範圍 83–207），偏高；左心室射出分率 LVEF 為 22.4 %（參考範圍 51–76%），偏低；左心室心肌質量 LVM 為 178.0 g（參考範圍 57–152），偏高。研究候選為「擴張型心肌病變（DCM）」（非診斷）。
建議的後續檢查方向
針對有此類量測發現時，可考慮依據臨床風險評估進行後續管理 [2]。
說明（未評估項目與限制）
本系統只有短軸 cine 影像，未評估 LGE。本結果為研究用原型系統，非診斷，請醫師複核。"""


def test_long_finding_sentence_becomes_a_list_and_keeps_every_number():
    blocks = restructure(TEXT)
    assert [b["type"] for b in blocks] == ["h", "p", "ul", "p", "h", "p", "h", "p", "p"]
    assert blocks[1]["text"] == "針對胸悶評估："
    assert len(blocks[2]["items"]) == 3 and blocks[2]["items"][1].startswith("左心室射出分率 LVEF 為 22.4 %")
    assert blocks[3]["text"] == "研究候選為「擴張型心肌病變（DCM）」（非診斷）。"  # the stop in a bracket pair never splits
    flat = "".join(b["text"] if b["type"] != "ul" else "".join(b["items"]) for b in blocks)
    for number in ("296.0", "22.4", "178.0", "83", "207", "51", "76", "57", "152", "[2]".strip("[]")):
        assert number in flat


def test_short_text_stays_paragraphs_and_markdown_has_list_marks():
    blocks = restructure("結論\n左心室射出分率偏低。研究候選為「正常（NOR）」（非診斷）。")
    assert [b["type"] for b in blocks] == ["h", "p", "p"]
    md = "\n".join(to_markdown(restructure(TEXT)))
    assert "**結論**" in md and "- 左心室射出分率 LVEF 為 22.4 %（參考範圍 51–76%），偏低" in md


@pytest.mark.parametrize("raw", [None, "", "   \n  "])
def test_empty_text_gives_none(raw):
    assert restructure(raw) is None


def test_findings_joined_by_commas_also_become_a_list():
    text = ("結論\n針對胸悶評估，左心室舒張末期容積 LVEDV 為 292.6 mL（參考範圍 83–207，偏高），"
            "左心室射出分率 LVEF 為 22.5 %（參考範圍 51–76%，偏低），左心室心肌質量 LVM 為 182.4 g（參考範圍 57–152，偏高）。"
            "研究候選為「擴張型心肌病變（DCM）」（非診斷）。")
    blocks = restructure(text)
    assert [b["type"] for b in blocks] == ["h", "p", "ul", "p"]
    assert blocks[1]["text"] == "針對胸悶評估：" and len(blocks[2]["items"]) == 3
    assert blocks[2]["items"][0].endswith("（參考範圍 83–207，偏高）")
