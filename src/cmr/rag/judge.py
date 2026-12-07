"""Judges support: asks a local LLM whether one guideline passage supports one claim.

The prompt comes from the sealed choke point (cmr.rag.prompt.build_judge_messages).
The input is a claim text and a passage text only.
A program check verifies the quoted evidence against the passage.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import random
import re
from typing import Any, Iterable, Mapping, Sequence

from cmr.deid.text import check_string
from cmr.rag.clients import LLMClientError
from cmr.rag.prompt import _strip_think_blocks, build_judge_messages

LABELS = ("supported", "partially", "unsupported", "contradicted")
ERROR_LABEL = "error"
MAX_REASON_WORDS = 30

FLAG_QUOTE_NOT_FOUND = "quote_not_found"
FLAG_QUOTE_MISSING = "quote_missing"
FLAG_REASON_TRUNCATED = "reason_truncated"
FLAG_PROMPT_BLOCKED = "prompt_blocked"
FLAG_PARSE_ERROR = "parse_error"
FLAG_CLIENT_ERROR = "client_error"
FLAG_NUMBER_NOT_IN_PASSAGE = "number_not_in_passage"
FLAG_PASSAGE_SENTENCES_DROPPED = "passage_sentences_dropped"

_QUOTE_REQUIRED = frozenset({"supported", "partially", "contradicted"})
_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;。！？])\s+|\n+")
_NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")
_MIN_SENTENCE_CHARS = 30


@dataclass(frozen=True)
class JudgeResult:
    """Holds one judge verdict. label is one of LABELS or 'error'."""

    label: str
    quote: str = ""
    reason: str = ""
    flags: tuple[str, ...] = ()
    raw_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "quote": self.quote,
            "reason": self.reason,
            "flags": list(self.flags),
            "raw_label": self.raw_label,
        }


def normalize_ws(text: str) -> str:
    """Collapses every whitespace run to one space and strips the ends."""
    return " ".join(str(text).split())


def quote_in_passage(quote: str, passage: str) -> bool:
    """Returns True when quote is a non-empty substring of passage, ignoring whitespace differences."""
    norm_quote = normalize_ws(quote)
    return bool(norm_quote) and norm_quote in normalize_ws(passage)


def _find_label_object(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    pos = text.find("{")
    while pos != -1:
        try:
            obj, _ = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and "label" in obj:
            return obj
        pos = text.find("{", pos + 1)
    return None


def parse_judge_output(raw_text: str) -> dict[str, Any] | None:
    """Extracts the judge JSON object from model text. Tolerates think blocks, fences and extra prose.

    Returns None when no JSON object with a "label" key exists.
    """
    if not isinstance(raw_text, str):
        return None
    cleaned, _ = _strip_think_blocks(raw_text)
    chunks = [m.group(1) for m in _FENCE_RE.finditer(cleaned)] + [cleaned]
    for chunk in chunks:
        obj = _find_label_object(chunk)
        if obj is not None:
            return obj
    return None


def sanitize_passage(text: str) -> tuple[str, int]:
    """Drops sentences that the personal-data scan flags (page headers, download banners, dates, URLs).

    Guideline pages carry such boilerplate. Dropping a flagged sentence keeps the scan strict.
    Returns (clean text, number of dropped sentences).
    """
    kept: list[str] = []
    dropped = 0
    for part in re.split(r"(?<=[.!?;。！？])\s+|\n+", text):
        piece = part.strip()
        if not piece:
            continue
        if check_string(piece):
            dropped += 1
            continue
        kept.append(piece)
    return " ".join(kept), dropped


def _number_values(text: str) -> set[float]:
    return {float(m.group(0)) for m in _NUMBER_RE.finditer(text)}


def numbers_missing(claim: str, passage: str) -> list[str]:
    """Returns the numbers in claim that do not occur in passage (compared as values)."""
    have = _number_values(passage)
    return [m.group(0) for m in _NUMBER_RE.finditer(claim) if float(m.group(0)) not in have]


def finalize_verdict(parsed: Mapping[str, Any] | None, passage: str) -> JudgeResult:
    """Validates a parsed object and applies the program checks (label set, quote, reason length)."""
    if not isinstance(parsed, Mapping):
        return JudgeResult(ERROR_LABEL, flags=(FLAG_PARSE_ERROR,))
    raw_label = parsed.get("label")
    label = raw_label.strip().lower() if isinstance(raw_label, str) else ""
    if label not in LABELS:
        return JudgeResult(ERROR_LABEL, flags=(FLAG_PARSE_ERROR,), raw_label=str(raw_label)[:40])
    quote = parsed.get("quote")
    quote = normalize_ws(quote) if isinstance(quote, str) else ""
    reason = parsed.get("reason")
    reason = normalize_ws(reason) if isinstance(reason, str) else ""
    flags: list[str] = []
    words = reason.split(" ") if reason else []
    if len(words) > MAX_REASON_WORDS:
        reason = " ".join(words[:MAX_REASON_WORDS])
        flags.append(FLAG_REASON_TRUNCATED)
    final = label
    if quote and not quote_in_passage(quote, passage):
        final = "unsupported"
        flags.append(FLAG_QUOTE_NOT_FOUND)
        quote = ""
    elif not quote and label in _QUOTE_REQUIRED:
        final = "unsupported"
        flags.append(FLAG_QUOTE_MISSING)
    return JudgeResult(final, quote=quote, reason=reason, flags=tuple(flags), raw_label=label)


def judge_claim(
    client: Any,
    claim: str,
    passage: str,
    retries: int = 1,
    *,
    model: str | None = None,
    max_tokens: int = 512,
    salts: Sequence[str] = (),
    secrets: Sequence[str] = (),
) -> JudgeResult:
    """Asks the client whether passage supports claim. Retries on client errors and unparsable output.

    A prompt that fails the pre-send scan is not sent. The result is 'error' with flag prompt_blocked.
    """
    passage, dropped_n = sanitize_passage(passage)
    extra_flags = (FLAG_PASSAGE_SENTENCES_DROPPED,) if dropped_n else ()
    try:
        prompt = build_judge_messages(claim, passage, salts=salts, secrets=secrets)
    except ValueError:
        return JudgeResult(ERROR_LABEL, flags=(FLAG_PROMPT_BLOCKED,))
    model_id = model if model is not None else str(getattr(client, "model", "") or "")
    last = JudgeResult(ERROR_LABEL, flags=(FLAG_PARSE_ERROR,))
    for _ in range(max(0, int(retries)) + 1):
        try:
            response = client.generate(prompt, model=model_id, temperature=0.0, max_tokens=max_tokens)
        except LLMClientError:
            last = JudgeResult(ERROR_LABEL, flags=(FLAG_CLIENT_ERROR,))
            continue
        last = finalize_verdict(parse_judge_output(getattr(response, "text", "")), passage)
        if last.label != ERROR_LABEL:
            return _apply_number_check(last, claim, passage, extra_flags)
    return last


def _apply_number_check(result: JudgeResult, claim: str, passage: str, extra_flags: tuple[str, ...]) -> JudgeResult:
    """Marks a claim as contradicted when it holds a number that the passage never states.

    The language model does not catch changed numbers reliably (calibration 2026-12-03), so the code checks this.
    """
    flags = tuple(result.flags) + extra_flags
    label = result.label
    if label in ("supported", "partially") and numbers_missing(claim, passage):
        label = "contradicted"
        flags += (FLAG_NUMBER_NOT_IN_PASSAGE,)
    return JudgeResult(label, quote=result.quote, reason=result.reason, flags=flags, raw_label=result.raw_label)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CalibrationReport:
    accuracy: float
    n: int
    # confusion[expected][predicted] = count. predicted includes 'error'.
    confusion: dict[str, dict[str, int]]
    results: list[JudgeResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"accuracy": self.accuracy, "n": self.n, "confusion": self.confusion}


def calibrate(
    client: Any,
    pairs: Iterable[tuple[str, str, str]],
    *,
    retries: int = 1,
    model: str | None = None,
) -> CalibrationReport:
    """Runs the judge on (claim, passage, expected_label) pairs. Returns accuracy and a confusion table."""
    columns = (*LABELS, ERROR_LABEL)
    confusion: dict[str, dict[str, int]] = {}
    results: list[JudgeResult] = []
    correct = 0
    n = 0
    for claim, passage, expected in pairs:
        if expected not in LABELS:
            raise ValueError(f"Unknown expected label {expected!r}")
        result = judge_claim(client, claim, passage, retries=retries, model=model)
        row = confusion.setdefault(expected, dict.fromkeys(columns, 0))
        row[result.label] += 1
        correct += int(result.label == expected)
        n += 1
        results.append(result)
    return CalibrationReport(correct / n if n else 0.0, n, confusion, results)


def _passage_fields(item: Any) -> tuple[str, str]:
    """Returns (doc_id, text) from an object, a mapping, or a (doc_id, text) tuple."""
    if isinstance(item, Mapping):
        return str(item["doc_id"]), str(item["text"])
    if isinstance(item, (tuple, list)):
        return str(item[0]), str(item[1])
    return str(item.doc_id), str(item.text)


def split_sentences(text: str) -> list[str]:
    """Splits text into sentences long enough to serve as a claim."""
    parts = (normalize_ws(p) for p in _SENTENCE_SPLIT_RE.split(text))
    return [p for p in parts if len(p) >= _MIN_SENTENCE_CHARS]


def change_number(sentence: str, rng: random.Random) -> str | None:
    """Replaces one number in sentence with a different value. Returns None when it has no number."""
    matches = list(_NUMBER_RE.finditer(sentence))
    if not matches:
        return None
    match = matches[rng.randrange(len(matches))]
    original = match.group(0)
    decimals = len(original.split(".")[1]) if "." in original else 0
    value = float(original)
    new_text = f"{value + 7:.{decimals}f}"
    for _ in range(10):
        candidate = value * rng.choice((0.5, 1.5, 2.0, 3.0)) + rng.choice((0, 1, 5, 10))
        text = f"{candidate:.{decimals}f}"
        if float(text) != value:
            new_text = text
            break
    return sentence[: match.start()] + new_text + sentence[match.end():]


def make_calibration_pairs(passages: Sequence[Any], rng: random.Random) -> list[tuple[str, str, str]]:
    """Builds (claim, passage_text, expected_label) pairs with known answers.

    The result is deterministic for a seeded rng.

    For each passage with a usable sentence:
    - claim = the sentence, passage = its own text -> 'supported'
    - same claim, passage = text of a passage from another document -> 'unsupported'
    - claim with one number changed, own passage -> 'contradicted' (only when the sentence has a number)
    """
    items = [(doc, sanitize_passage(txt)[0]) for doc, txt in (_passage_fields(p) for p in passages)]
    pairs: list[tuple[str, str, str]] = []
    for doc_id, text in items:
        sentences = split_sentences(text)
        if not sentences:
            continue
        with_numbers = [s for s in sentences if _NUMBER_RE.search(s)]
        claim = rng.choice(with_numbers or sentences)
        pairs.append((claim, text, "supported"))
        others = [other_text for other_doc, other_text in items if other_doc != doc_id]
        if others:
            pairs.append((claim, others[rng.randrange(len(others))], "unsupported"))
        changed = change_number(claim, rng)
        if changed is not None:
            pairs.append((changed, text, "contradicted"))
    return pairs
