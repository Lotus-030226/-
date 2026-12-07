"""Restructures the module 5 text for reading. No word is added or removed; only line breaks and list marks change.

The text of module 5 has three headed parts. A long sentence that lists many findings joined by "；" becomes a list.
A safety check compares all numbers and all characters before and after; on any difference the raw text is kept.
"""
from __future__ import annotations

import re
from typing import Any

HEADINGS = ("結論", "建議的後續檢查方向")
_HEADING_RE = re.compile(r"^(結論|建議的後續檢查方向|說明[（(][^）)\n]*[）)]|說明)\s*$")
_SPLIT_MIN = 3  # a sentence with at least this many "；" parts becomes a list
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_SKIP = re.compile(r"[\s，、；：:。.\-•・]+")


def _sentences(body: str) -> list[str]:
    """Splits a body at the Chinese full stop. The stop stays with its sentence. A stop inside 「」 or （） does not split."""
    out: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in body:
        buf.append(ch)
        if ch in "「（(":
            depth += 1
        elif ch in "」）)":
            depth = max(0, depth - 1)
        elif ch == "。" and depth == 0:
            out.append("".join(buf).strip())
            buf = []
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return [s for s in out if s]


_MEASURE_RE = re.compile(r"為\s*-?\d")  # a clause like "左心室射出分率 LVEF 為 22.4 %"


def _split_clauses(sentence: str, mark: str = "；") -> list[str]:
    """Splits at a mark ("；" or "，") outside brackets."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in sentence:
        if ch in "「（(":
            depth += 1
        elif ch in "」）)":
            depth = max(0, depth - 1)
        if ch == mark and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _comma_list(sentence: str) -> list[str] | None:
    """A sentence of findings joined by "，": return intro plus one clause per measurement, else None.

    The first returned item may be an intro that holds no measurement (it starts with 針對).
    """
    parts = _split_clauses(sentence, "，")
    flags = [bool(_MEASURE_RE.search(p)) for p in parts]
    if sum(flags) < _SPLIT_MIN:
        return None
    out: list[str] = []
    intro: list[str] = []
    for part, is_m in zip(parts, flags):
        if is_m:
            out.append(part)
        elif out:
            out[-1] += "，" + part  # a remark after a measurement stays with it
        else:
            intro.append(part)
    if intro:
        out[0:0] = ["，".join(intro) + "，"]
    return out


def _blocks_of_body(body: str) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for line in [x.strip() for x in body.split("\n") if x.strip()]:
        for sentence in _sentences(line):
            body_text = sentence.rstrip("。")
            clauses = _split_clauses(body_text)
            if len(clauses) < _SPLIT_MIN:
                clauses = _comma_list(body_text) or clauses
            if len(clauses) >= _SPLIT_MIN:
                first = clauses[0]
                head, sep, rest = first.partition("，")
                if sep and head.startswith("針對") and len(head) <= 30:
                    blocks.append({"type": "p", "text": head + "："})
                    clauses[0] = rest
                    if not rest:
                        clauses = clauses[1:]
                blocks.append({"type": "ul", "items": clauses})
            else:
                blocks.append({"type": "p", "text": sentence})
    return blocks


def _flat(blocks: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for b in blocks:
        if b["type"] == "ul":
            parts += b["items"]
        else:
            parts.append(b["text"])
    return "".join(parts)


def restructure(text: str | None) -> list[dict[str, Any]] | None:
    """Returns blocks ({"type": "h"|"p"|"ul"}) or None when the text is empty or the safety check fails."""
    raw = (text or "").strip()
    if not raw:
        return None
    blocks: list[dict[str, Any]] = []
    body: list[str] = []

    def flush() -> None:
        if body:
            blocks.extend(_blocks_of_body("\n".join(body)))
            body.clear()

    for line in raw.replace("\r\n", "\n").split("\n"):
        if _HEADING_RE.match(line.strip()):
            flush()
            blocks.append({"type": "h", "text": line.strip()})
        else:
            body.append(line)
    flush()
    if not any(b["type"] != "h" for b in blocks):
        return None
    before = _SKIP.sub("", raw)
    after = _SKIP.sub("", "".join(b["text"] if b["type"] == "h" else _flat([b]) for b in blocks))
    # Only marks change ("針對X：" for "針對X，", no stop after a list item), and marks are skipped in this check.
    if before != after or _NUM_RE.findall(raw) != _NUM_RE.findall(
            "".join(b["text"] if b["type"] == "h" else _flat([b]) for b in blocks)):
        return None
    return blocks


def to_markdown(blocks: list[dict[str, Any]]) -> list[str]:
    """Returns markdown lines (no quote mark) for the blocks."""
    out: list[str] = []
    for b in blocks:
        if b["type"] == "h":
            out += [f"**{b['text']}**", ""]
        elif b["type"] == "ul":
            out += [f"- {i}" for i in b["items"]] + [""]
        else:
            out += [b["text"], ""]
    return out[:-1] if out and out[-1] == "" else out
