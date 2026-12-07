"""Scrubs and scans text, table (CSV/TSV), and JSON files for personal data."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import re
from typing import Any, Sequence

from cmr.deid.rules import (
    DATE_RE,
    EMAIL_RE,
    ADDRESS_LABELS,
    FIELD_LABEL_RE,
    ID_LABEL_RE,
    IP_RE,
    MRN_RE,
    NEXT_LABEL_SPLIT_RE,
    PHONE_RE,
    TAIWAN_ID_RE,
    URL_RE,
    classify_personal_field,
    is_plausible_date,
    is_token,
    inside_any,
    is_valid_taiwan_id,
    overlaps_any,
    protected_token_spans,
)
from cmr.deid.tokens import TokenStore


def load_name_dict(dict_path: Path | None) -> list[str]:
    """Reads one name per line from dict_path, sorted longest first."""
    if dict_path is None:
        return []
    lines = Path(dict_path).read_text(encoding="utf-8-sig").splitlines()
    unique = {line.strip() for line in lines if line.strip()}
    return sorted(unique, key=len, reverse=True)


def compile_dict_pattern(names: Sequence[str]) -> re.Pattern[str] | None:
    """Builds one regex matching all dictionary names with word-safe ASCII bounds."""
    cleaned = sorted({n.strip() for n in names if n.strip()}, key=len, reverse=True)
    if not cleaned:
        return None
    parts: list[str] = []
    for name in cleaned:
        escaped = re.escape(name)
        prefix = r"(?<![A-Za-z0-9_])" if name[0].isascii() and (name[0].isalnum() or name[0] == "_") else ""
        suffix = r"(?![A-Za-z0-9_])" if name[-1].isascii() and (name[-1].isalnum() or name[-1] == "_") else ""
        parts.append(f"{prefix}{escaped}{suffix}")
    return re.compile("|".join(parts), re.IGNORECASE)


def _canonical_dict_lookup(names: Sequence[str]) -> dict[str, str]:
    """Maps lowercase dictionary names to their canonical spelling."""
    return {name.strip().lower(): name.strip() for name in names if name.strip()}


def _canonical_personal(value: str, kind: str, lookup: dict[str, str]) -> str:
    """Normalizes a personal field value so that free text and cells give one token."""
    if kind == "name":
        return lookup.get(value.lower(), value)
    if kind == "taiwan_id" and is_valid_taiwan_id(value):
        return value.upper()
    return value


def _add_count(counts: dict[str, int], key: str, amount: int = 1) -> None:
    if amount > 0:
        counts[key] = counts.get(key, 0) + amount


def _merge_counts(target: dict[str, int], delta: dict[str, int]) -> None:
    for key, value in delta.items():
        if value > 0:
            target[key] = target.get(key, 0) + value


def _extract_label_value(raw_val: str) -> tuple[str, int]:
    """Returns the trimmed field value and its character length inside raw_val."""
    split_match = NEXT_LABEL_SPLIT_RE.search(raw_val)
    end_idx = split_match.start() if split_match else len(raw_val)
    segment = raw_val[:end_idx]
    stripped = segment.rstrip(" \t。；、")
    return stripped, len(stripped)


_CJK_RE = re.compile(r"[\u3400-\u9fff]")
_EN_TITLE_PREFIX_RE = re.compile(r"^(?:Dr|Mr|Mrs|Ms|Miss|Prof)\.?\s+", re.IGNORECASE)
_EN_TITLE_SUFFIX_RE = re.compile(r",?\s+(?:MD|M\.D\.|PhD|RN)\.?$", re.IGNORECASE)
_CJK_TITLE_SUFFIX_RE = re.compile(r"(?:先生|小姐|醫師|女士|老師|護理師)$")
_SENTENCE_STOP_RE = re.compile(r"(?<!\b[A-Z])\.(?=\s|$)|。")
_TECHNICAL_LABEL_WORDS = frozenset({
    "file", "series", "study", "protocol", "sequence", "image", "scan", "scanner",
    "device", "station", "model", "drug", "test", "product", "software", "coil", "folder",
})


def _name_span(value: str) -> tuple[int, int]:
    """Returns the span of the person name inside a label value.

    The name ends at a sentence stop; in CJK text also at a space. Titles such as
    Dr., Mr., 先生, 小姐, and 醫師 are not part of the name.
    """
    start = 0
    prefix = _EN_TITLE_PREFIX_RE.match(value)
    if prefix:
        start = prefix.end()
    end = len(value)
    stop = _SENTENCE_STOP_RE.search(value, start)
    if stop:
        end = stop.start()
    segment = value[start:end]
    if _CJK_RE.search(segment):
        first = re.match(r"\s*\S+", segment)
        if first:
            end = start + first.end()
    segment = value[start:end].rstrip()
    trimmed = _CJK_TITLE_SUFFIX_RE.sub("", segment)
    trimmed = _EN_TITLE_SUFFIX_RE.sub("", trimmed).rstrip()
    if not trimmed.strip():
        trimmed = segment
    lead = len(trimmed) - len(trimmed.lstrip())
    return start + lead, start + len(trimmed)


def _technical_label(text: str, label_start: int) -> bool:
    """Returns True for "series name:" or "file name:": a technical name, not a person."""
    before = text[max(0, label_start - 24):label_start]
    last = re.search(r"([A-Za-z]+)[\s_\-]*$", before)
    return bool(last and last.group(1).lower() in _TECHNICAL_LABEL_WORDS)


def name_variants(value: str) -> set[str]:
    """Returns the name forms to replace in the batch: full value and the name part."""
    start, end = _name_span(value)
    return {v.strip() for v in (value, value[start:end]) if v.strip()}


# Full-width digits and signs map one character to one character.
# Thus a match span in the ASCII view is the same span in the original text.
_FULLWIDTH_TO_ASCII = str.maketrans("０１２３４５６７８９＋－．（）／：", "0123456789+-.()/:")


def _ascii_view(text: str) -> str:
    """Returns text with full-width digits and signs as ASCII (same length)."""
    return text.translate(_FULLWIDTH_TO_ASCII)


def _replace_pattern(
    text: str,
    pattern: re.Pattern[str],
    category: str,
    token_kind: str,
    tokens: TokenStore,
    counts: dict[str, int],
    *,
    validator: Any = None,
    normalizer: Any = None,
) -> str:
    """Replaces all non-token regex matches in text with deterministic tokens."""
    protected = protected_token_spans(text)
    view = _ascii_view(text)
    pieces: list[str] = []
    last = 0
    for match in pattern.finditer(view):
        span = match.span()
        if overlaps_any(span, protected):
            continue
        raw = match.group(0)
        if validator is not None and not validator(raw):
            continue
        canonical = normalizer(raw) if normalizer is not None else raw
        _add_count(counts, category)
        pieces.append(text[last:span[0]])
        pieces.append(tokens.tokenize(canonical, token_kind))
        last = span[1]
    pieces.append(text[last:])
    return "".join(pieces)


def deid_string(
    text: str,
    tokens: TokenStore,
    *,
    name_dict: Sequence[str] = (),
    dict_pattern: re.Pattern[str] | None = None,
    dict_lookup: dict[str, str] | None = None,
    discovered_names: set[str] | None = None,
) -> tuple[str, dict[str, int]]:
    """De-identifies one string and return (clean_text, counts)."""
    counts: dict[str, int] = {}
    if not text:
        return text, counts

    current = text
    lookup = dict_lookup if dict_lookup is not None else _canonical_dict_lookup(name_dict)
    active_dict_re = dict_pattern if dict_pattern is not None else compile_dict_pattern(name_dict)

    # 0. Replaces URLs and e-mail addresses first. A name inside them must not
    # become a token before the full address is found.
    current = _replace_pattern(current, URL_RE, "url", "url", tokens, counts)
    current = _replace_pattern(current, EMAIL_RE, "email", "email", tokens, counts)

    # 1. Replaces the full value after identifier labels (ID, MRN, 病歷號, 身分證).
    protected = protected_token_spans(current)

    def _sub_id_label(match: re.Match[str]) -> str:
        val_text = match.group(2)
        if is_token(val_text) or overlaps_any(match.span(2), protected):
            return match.group(0)
        if is_valid_taiwan_id(val_text):
            tok = tokens.tokenize(val_text.upper(), "taiwan_id")
            _add_count(counts, "taiwan_id")
        else:
            tok = tokens.tokenize(val_text, "id")
            _add_count(counts, "mrn")
        return f"{match.group(1)}{tok}"

    current = ID_LABEL_RE.sub(_sub_id_label, current)

    # 2. Replaces values after known person-name field labels.
    protected = protected_token_spans(current)

    def _sub_label(match: re.Match[str]) -> str:
        val_start = match.start(2)
        val_text, val_len = _extract_label_value(match.group(2))
        if not val_text or val_len == 0:
            return match.group(0)
        val_span = (val_start, val_start + val_len)
        if is_token(val_text) or overlaps_any(val_span, protected):
            return match.group(0)
        if _technical_label(match.string, match.start()):
            return match.group(0)
        remainder = match.group(2)[val_len:]
        label = re.sub(r"[\s:：=]+", "", match.group(1)).lower()
        if (
            label not in ADDRESS_LABELS
            and not is_valid_taiwan_id(val_text)
            and not MRN_RE.fullmatch(val_text)
        ):
            name_start, name_end = _name_span(val_text)
            name = val_text[name_start:name_end]
            if is_token(name) or name.strip().lower() in _NOT_NAMES:
                return match.group(0)
            canonical = lookup.get(name.lower(), name)
            tok = tokens.tokenize(canonical, "name")
            _add_count(counts, "name")
            if discovered_names is not None:
                discovered_names.update(v for v in name_variants(val_text) if len(v) >= 2)
            new_value = val_text[:name_start] + tok + val_text[name_end:]
            return f"{match.group(1)}{new_value}{remainder}"
        if label in ADDRESS_LABELS:
            tok = tokens.tokenize(val_text, "text")
            _add_count(counts, "address")
        elif is_valid_taiwan_id(val_text):
            tok = tokens.tokenize(val_text.upper(), "taiwan_id")
            _add_count(counts, "taiwan_id")
        elif MRN_RE.fullmatch(val_text):
            tok = tokens.tokenize(val_text, "id")
            _add_count(counts, "mrn")
        else:
            canonical = lookup.get(val_text.lower(), val_text)
            tok = tokens.tokenize(canonical, "name")
            _add_count(counts, "name")
            if discovered_names is not None and len(val_text) >= 2:
                discovered_names.add(val_text)
        return f"{match.group(1)}{tok}{remainder}"

    current = FIELD_LABEL_RE.sub(_sub_label, current)

    # 3. Replaces dictionary names and names discovered from field labels.
    if active_dict_re is not None:
        current = _replace_pattern(
            current,
            active_dict_re,
            "name",
            "name",
            tokens,
            counts,
            normalizer=lambda v: lookup.get(v.strip().lower(), v.strip()),
        )
    if discovered_names:
        extra_re = compile_dict_pattern(sorted(discovered_names))
        if extra_re is not None:
            extra_lookup = _canonical_dict_lookup(sorted(discovered_names))
            current = _replace_pattern(
                current,
                extra_re,
                "name",
                "name",
                tokens,
                counts,
                normalizer=lambda v: extra_lookup.get(v.strip().lower(), v.strip()),
            )

    # 4. Replaces structured patterns in specificity order.
    current = _replace_pattern(
        current,
        TAIWAN_ID_RE,
        "taiwan_id",
        "taiwan_id",
        tokens,
        counts,
        validator=is_valid_taiwan_id,
        normalizer=lambda v: v.strip().upper(),
    )
    current = _replace_pattern(current, PHONE_RE, "phone", "phone", tokens, counts)
    current = _replace_pattern(current, IP_RE, "ip", "ip", tokens, counts)
    current = _replace_pattern(
        current, DATE_RE, "date", "date", tokens, counts, validator=is_plausible_date
    )
    current = _replace_pattern(current, MRN_RE, "mrn", "id", tokens, counts)

    return current, counts


def check_string(
    text: str,
    *,
    name_dict: Sequence[str] = (),
    dict_pattern: re.Pattern[str] | None = None,
) -> dict[str, int]:
    """Scans text for remaining personal identifiers and returns counts by type."""
    counts: dict[str, int] = {}
    if not text:
        return counts

    # A match fully inside a token is clean. A match that only overlaps a token
    # (for example "NM_... @hospital.org" or "Name: NM_... Lee") is a hit.
    token_spans = protected_token_spans(text)
    occupied: list[tuple[int, int]] = []

    def _skip(span: tuple[int, int]) -> bool:
        return inside_any(span, token_spans) or overlaps_any(span, occupied)

    active_dict_re = dict_pattern if dict_pattern is not None else compile_dict_pattern(name_dict)

    # Checks values after identifier labels.
    for match in ID_LABEL_RE.finditer(text):
        span = match.span(2)
        if is_token(match.group(2)) or _skip(span):
            continue
        occupied.append(span)
        _add_count(counts, "mrn")

    # Checks values after field labels.
    for match in FIELD_LABEL_RE.finditer(text):
        val_start = match.start(2)
        val_text, val_len = _extract_label_value(match.group(2))
        if not val_text or val_len == 0 or is_token(val_text):
            continue
        if _technical_label(text, match.start()):
            continue
        label = re.sub(r"[\s:：=]+", "", match.group(1)).lower()
        if label not in ADDRESS_LABELS:
            name_start, name_end = _name_span(val_text)
            name = val_text[name_start:name_end]
            if is_token(name) or name.strip().lower() in _NOT_NAMES:
                continue
            span = (val_start + name_start, val_start + name_end)
        else:
            span = (val_start, val_start + val_len)
        if _skip(span):
            continue
        occupied.append(span)
        _add_count(counts, "name")

    # Checks dictionary names.
    if active_dict_re is not None:
        for match in active_dict_re.finditer(text):
            span = match.span()
            if _skip(span):
                continue
            occupied.append(span)
            _add_count(counts, "name")

    # Checks structured regex patterns in specificity order.
    checks: list[tuple[str, re.Pattern[str], Any]] = [
        ("url", URL_RE, None),
        ("email", EMAIL_RE, None),
        ("taiwan_id", TAIWAN_ID_RE, is_valid_taiwan_id),
        ("phone", PHONE_RE, None),
        ("ip", IP_RE, None),
        ("date", DATE_RE, is_plausible_date),
        ("mrn", MRN_RE, None),
    ]
    view = _ascii_view(text)
    for category, pattern, validator in checks:
        for match in pattern.finditer(view):
            span = match.span()
            if _skip(span):
                continue
            if validator is not None and not validator(match.group(0)):
                continue
            occupied.append(span)
            _add_count(counts, category)

    return counts


_MD_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*$")


def _md_cells(line: str, offset: int) -> list[tuple[int, int, str]] | None:
    """Returns (start, end, text) for each cell of a Markdown table row, or None."""
    stripped = line.strip()
    if not stripped.startswith("|") or stripped.count("|") < 2:
        return None
    cells: list[tuple[int, int, str]] = []
    bars = [idx for idx, ch in enumerate(line) if ch == "|"]
    for left, right in zip(bars, bars[1:]):
        inner = line[left + 1:right]
        text = inner.strip()
        start = left + 1 + (len(inner) - len(inner.lstrip()))
        cells.append((offset + start, offset + start + len(text), text))
    return cells


def markdown_value_spans(text: str) -> list[tuple[int, int, str]]:
    """Finds personal values in Markdown tables: (start, end, token kind).

    It handles two shapes. One is a header row with personal column names ("| 姓名 | 年齡 |").
    The other is a label-value row ("| 姓名 | 王小明 |").
    """
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)
    spans: list[tuple[int, int, str]] = []
    idx = 0
    while idx < len(lines):
        cells = _md_cells(lines[idx].rstrip("\r\n"), offsets[idx])
        if cells is None:
            idx += 1
            continue
        if idx + 1 < len(lines) and _MD_SEPARATOR_RE.match(lines[idx + 1]):
            columns = {
                col: kind
                for col, (_, _, head) in enumerate(cells)
                if (kind := classify_personal_field(head)) is not None
            }
            idx += 2
            while idx < len(lines):
                row = _md_cells(lines[idx].rstrip("\r\n"), offsets[idx])
                if row is None:
                    break
                for col, kind in columns.items():
                    if col < len(row) and row[col][2] and not is_token(row[col][2]):
                        spans.append((row[col][0], row[col][1], kind))
                idx += 1
            continue
        for (_, _, label), value in zip(cells, cells[1:]):
            kind = classify_personal_field(label)
            if kind is not None and value[2] and not is_token(value[2]):
                spans.append((value[0], value[1], kind))
        idx += 1
    return spans


def _deid_markdown_tables(
    text: str,
    tokens: TokenStore,
    counts: dict[str, int],
    lookup: dict[str, str],
    discovered: set[str],
) -> str:
    """Replaces personal values in Markdown tables with tokens."""
    for start, end, kind in sorted(markdown_value_spans(text), reverse=True):
        value = text[start:end]
        canonical = _canonical_personal(value, kind, lookup)
        if kind == "name" and len(value) >= 2:
            discovered.add(value)
        _add_count(counts, kind)
        text = text[:start] + tokens.tokenize(canonical, kind) + text[end:]
    return text


def deid_text_file(
    src_path: Path,
    dst_path: Path | None,
    tokens: TokenStore,
    *,
    name_dict: Sequence[str] = (),
    dry_run: bool = False,
) -> dict[str, int]:
    """De-identifies a plain text file (.txt, .md, .log)."""
    raw = src_path.read_text(encoding="utf-8-sig")
    dict_re = compile_dict_pattern(name_dict)
    lookup = _canonical_dict_lookup(name_dict)
    discovered: set[str] = set()

    table_counts: dict[str, int] = {}
    raw = _deid_markdown_tables(raw, tokens, table_counts, lookup, discovered)

    # First pass discovers names after labels; second pass catches later mentions.
    cleaned, counts = deid_string(
        raw,
        tokens,
        dict_pattern=dict_re,
        dict_lookup=lookup,
        discovered_names=discovered,
    )
    if discovered:
        extra_re = compile_dict_pattern(sorted(discovered))
        if extra_re is not None:
            extra_lookup = _canonical_dict_lookup(sorted(discovered))
            cleaned, extra_counts = deid_string(
                cleaned,
                tokens,
                dict_pattern=extra_re,
                dict_lookup=extra_lookup,
            )
            _merge_counts(counts, extra_counts)
    _merge_counts(counts, table_counts)

    if not dry_run and dst_path is not None:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_text(cleaned, encoding="utf-8")
    return counts


def check_text_file(path: Path, *, name_dict: Sequence[str] = ()) -> dict[str, int]:
    """Scans a plain text file and returns hit counts by type."""
    raw = path.read_text(encoding="utf-8-sig")
    dict_re = compile_dict_pattern(name_dict)
    counts = check_string(raw, dict_pattern=dict_re)
    for _, _, kind in markdown_value_spans(raw):
        _add_count(counts, kind)
    return counts


def deid_table_file(
    src_path: Path,
    dst_path: Path | None,
    tokens: TokenStore,
    *,
    delimiter: str = ",",
    name_dict: Sequence[str] = (),
    dry_run: bool = False,
) -> dict[str, int]:
    """De-identifies a CSV or TSV file while keeping its table shape."""
    raw = src_path.read_text(encoding="utf-8-sig")
    rows = list(csv.reader(io.StringIO(raw), delimiter=delimiter))
    dict_re = compile_dict_pattern(name_dict)
    lookup = _canonical_dict_lookup(name_dict)
    counts: dict[str, int] = {}
    discovered: set[str] = set()

    if not rows:
        if not dry_run and dst_path is not None:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            dst_path.write_text("", encoding="utf-8")
        return counts

    header = rows[0]
    personal_cols: dict[int, str] = {}
    clean_header: list[str] = []
    for idx, col_name in enumerate(header):
        kind = classify_personal_field(col_name)
        if kind is not None:
            personal_cols[idx] = kind
        scrubbed_col, col_counts = deid_string(
            col_name,
            tokens,
            dict_pattern=dict_re,
            dict_lookup=lookup,
        )
        _merge_counts(counts, col_counts)
        clean_header.append(scrubbed_col)

    out_rows: list[list[str]] = [clean_header]
    for row in rows[1:]:
        clean_row: list[str] = []
        for idx, cell in enumerate(row):
            stripped = cell.strip()
            if idx in personal_cols and stripped and not is_token(stripped):
                kind = personal_cols[idx]
                canonical = _canonical_personal(stripped, kind, lookup)
                clean_row.append(tokens.tokenize(canonical, kind))
                _add_count(counts, kind)
                if kind == "name" and len(stripped) >= 2:
                    discovered.add(stripped)
            else:
                scrubbed_cell, cell_counts = deid_string(
                    cell,
                    tokens,
                    dict_pattern=dict_re,
                    dict_lookup=lookup,
                    discovered_names=discovered,
                )
                _merge_counts(counts, cell_counts)
                clean_row.append(scrubbed_cell)
        out_rows.append(clean_row)

    # Second pass across non-personal cells if names were discovered in rows.
    if discovered:
        extra_re = compile_dict_pattern(sorted(discovered))
        if extra_re is not None:
            extra_lookup = _canonical_dict_lookup(sorted(discovered))
            for r_idx in range(1, len(out_rows)):
                for c_idx, cell in enumerate(out_rows[r_idx]):
                    if c_idx in personal_cols:
                        continue
                    scrubbed, extra_counts = deid_string(
                        cell,
                        tokens,
                        dict_pattern=extra_re,
                        dict_lookup=extra_lookup,
                    )
                    _merge_counts(counts, extra_counts)
                    out_rows[r_idx][c_idx] = scrubbed

    if not dry_run and dst_path is not None:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.StringIO()
        writer = csv.writer(buf, delimiter=delimiter, lineterminator="\n")
        writer.writerows(out_rows)
        dst_path.write_text(buf.getvalue(), encoding="utf-8")
    return counts


def check_table_file(
    path: Path,
    *,
    delimiter: str = ",",
    name_dict: Sequence[str] = (),
) -> dict[str, int]:
    """Scans a CSV or TSV file for remaining personal identifiers."""
    raw = path.read_text(encoding="utf-8-sig")
    rows = list(csv.reader(io.StringIO(raw), delimiter=delimiter))
    dict_re = compile_dict_pattern(name_dict)
    counts: dict[str, int] = {}
    if not rows:
        return counts

    personal_cols: dict[int, str] = {}
    for idx, col_name in enumerate(rows[0]):
        kind = classify_personal_field(col_name)
        if kind is not None:
            personal_cols[idx] = kind
        _merge_counts(counts, check_string(col_name, dict_pattern=dict_re))

    for row in rows[1:]:
        for idx, cell in enumerate(row):
            stripped = cell.strip()
            if idx in personal_cols and stripped and not is_token(stripped):
                _add_count(counts, personal_cols[idx])
                continue
            _merge_counts(counts, check_string(cell, dict_pattern=dict_re))
    return counts


def _tokenize_personal_value(
    value: Any,
    kind: str,
    tokens: TokenStore,
    counts: dict[str, int],
    *,
    dict_re: re.Pattern[str] | None,
    lookup: dict[str, str],
    discovered: set[str],
) -> Any:
    """Tokenizes a value under a personal key. Lists get the same kind for each item."""
    if isinstance(value, list):
        return [
            _tokenize_personal_value(
                item, kind, tokens, counts, dict_re=dict_re, lookup=lookup, discovered=discovered
            )
            for item in value
        ]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        _add_count(counts, kind)
        return tokens.tokenize(str(value), kind)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or is_token(stripped):
            return value
        canonical = _canonical_personal(stripped, kind, lookup)
        _add_count(counts, kind)
        if kind == "name" and len(stripped) >= 2:
            discovered.add(stripped)
        return tokens.tokenize(canonical, kind)
    # A dict under a personal key: scrub it as a normal node.
    return _deid_json_node(value, tokens, counts, dict_re=dict_re, lookup=lookup, discovered=discovered)


def _deid_json_node(
    node: Any,
    tokens: TokenStore,
    counts: dict[str, int],
    *,
    dict_re: re.Pattern[str] | None,
    lookup: dict[str, str],
    discovered: set[str],
) -> Any:
    if isinstance(node, dict):
        result: dict[str, Any] = {}
        for key, value in node.items():
            key_str = str(key)
            new_key, key_counts = deid_string(
                key_str,
                tokens,
                dict_pattern=dict_re,
                dict_lookup=lookup,
            )
            _merge_counts(counts, key_counts)
            field_kind = classify_personal_field(key_str)
            if (
                field_kind is not None
                and isinstance(value, (str, int, float, list))
                and not isinstance(value, bool)
            ):
                result[new_key] = _tokenize_personal_value(
                    value,
                    field_kind,
                    tokens,
                    counts,
                    dict_re=dict_re,
                    lookup=lookup,
                    discovered=discovered,
                )
            else:
                result[new_key] = _deid_json_node(
                    value,
                    tokens,
                    counts,
                    dict_re=dict_re,
                    lookup=lookup,
                    discovered=discovered,
                )
        return result
    if isinstance(node, list):
        return [
            _deid_json_node(
                item,
                tokens,
                counts,
                dict_re=dict_re,
                lookup=lookup,
                discovered=discovered,
            )
            for item in node
        ]
    if isinstance(node, str):
        cleaned, str_counts = deid_string(
            node,
            tokens,
            dict_pattern=dict_re,
            dict_lookup=lookup,
            discovered_names=discovered,
        )
        _merge_counts(counts, str_counts)
        return cleaned
    return node


def deid_json_file(
    src_path: Path,
    dst_path: Path | None,
    tokens: TokenStore,
    *,
    name_dict: Sequence[str] = (),
    dry_run: bool = False,
) -> dict[str, int]:
    """De-identifies string values and personal-field keys in a JSON file."""
    data = json.loads(src_path.read_text(encoding="utf-8-sig"))
    dict_re = compile_dict_pattern(name_dict)
    lookup = _canonical_dict_lookup(name_dict)
    counts: dict[str, int] = {}
    discovered: set[str] = set()

    cleaned = _deid_json_node(
        data,
        tokens,
        counts,
        dict_re=dict_re,
        lookup=lookup,
        discovered=discovered,
    )
    if discovered:
        extra_re = compile_dict_pattern(sorted(discovered))
        if extra_re is not None:
            extra_lookup = _canonical_dict_lookup(sorted(discovered))
            cleaned = _deid_json_node(
                cleaned,
                tokens,
                counts,
                dict_re=extra_re,
                lookup=extra_lookup,
                discovered=set(),
            )

    if not dry_run and dst_path is not None:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(cleaned, indent=2, ensure_ascii=False) + "\n"
        dst_path.write_text(payload, encoding="utf-8")
    return counts


def _personal_value_hits(value: Any) -> int:
    """Counts raw (not tokenized) scalar values under a personal key, also inside lists."""
    if isinstance(value, list):
        return sum(_personal_value_hits(item) for item in value)
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, (int, float)):
        return 1
    if isinstance(value, str):
        stripped = value.strip()
        return 1 if stripped and not is_token(stripped) else 0
    return 0


def _check_json_node(
    node: Any,
    counts: dict[str, int],
    *,
    dict_re: re.Pattern[str] | None,
) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            key_str = str(key)
            _merge_counts(counts, check_string(key_str, dict_pattern=dict_re))
            field_kind = classify_personal_field(key_str)
            if field_kind is not None:
                _add_count(counts, field_kind, _personal_value_hits(value))
                if not isinstance(value, (dict, list)):
                    continue
            _check_json_node(value, counts, dict_re=dict_re)
    elif isinstance(node, list):
        for item in node:
            _check_json_node(item, counts, dict_re=dict_re)
    elif isinstance(node, str):
        _merge_counts(counts, check_string(node, dict_pattern=dict_re))


def check_json_file(path: Path, *, name_dict: Sequence[str] = ()) -> dict[str, int]:
    """Scans a JSON file for remaining personal identifiers."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    dict_re = compile_dict_pattern(name_dict)
    counts: dict[str, int] = {}
    _check_json_node(data, counts, dict_re=dict_re)
    return counts


# Batch name discovery. The names stay in memory only; they are never written.


# Common words and defined terms that are never batch names.
_NOT_NAMES = frozenset({
    "yes", "no", "none", "null", "nil", "n/a", "na", "unknown", "anonymous", "male",
    "female", "other", "primary", "secondary", "original", "derived", "cine", "test",
    "patient", "doctor", "nurse", "true", "false", "sax", "lax", "mri", "cmr", "ct",
    "left", "right", "normal", "abnormal", "unnamed", "anon", "redacted", "removed",
    "男", "女", "無", "不詳", "未知", "病人", "病患", "患者", "醫師",
})


def plausible_name(value: str) -> bool:
    """Returns True for a value that can be a person name (not a token or a number)."""
    text = value.strip()
    if not text or is_token(text) or not any(ch.isalpha() for ch in text):
        return False
    if text.lower() in _NOT_NAMES:
        return False
    if text.isascii():
        return len(text) >= 3
    return len(text) >= 2


def _label_names(raw: str) -> set[str]:
    names: set[str] = set()
    for match in FIELD_LABEL_RE.finditer(raw):
        label = re.sub(r"[\s:：=]+", "", match.group(1)).lower()
        if label in ADDRESS_LABELS or _technical_label(raw, match.start()):
            continue
        value, _ = _extract_label_value(match.group(2))
        if is_valid_taiwan_id(value) or MRN_RE.fullmatch(value):
            continue
        names.update(v for v in name_variants(value) if plausible_name(v))
    for start, end, kind in markdown_value_spans(raw):
        if kind == "name" and plausible_name(raw[start:end]):
            names.add(raw[start:end].strip())
    return names


def names_from_text_file(path: Path) -> set[str]:
    """Collects names after name labels and in Markdown name columns."""
    return _label_names(path.read_text(encoding="utf-8-sig"))


def names_from_table_file(path: Path, *, delimiter: str) -> set[str]:
    """Collects names from name columns and from labels inside cells."""
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8-sig")), delimiter=delimiter))
    names: set[str] = set()
    if not rows:
        return names
    name_cols = {i for i, col in enumerate(rows[0]) if classify_personal_field(col) == "name"}
    for row in rows[1:]:
        for idx, cell in enumerate(row):
            if idx in name_cols and plausible_name(cell):
                names.add(cell.strip())
            else:
                names |= _label_names(cell)
    return names


def _json_names(node: Any, names: set[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if classify_personal_field(str(key)) == "name":
                items = value if isinstance(value, list) else [value]
                for item in items:
                    if isinstance(item, str) and plausible_name(item):
                        names.add(item.strip())
            _json_names(value, names)
    elif isinstance(node, list):
        for item in node:
            _json_names(item, names)
    elif isinstance(node, str):
        names |= _label_names(node)


def names_from_json_file(path: Path) -> set[str]:
    """Collects names under name keys and after labels in string values."""
    names: set[str] = set()
    _json_names(json.loads(path.read_text(encoding="utf-8-sig")), names)
    return names
