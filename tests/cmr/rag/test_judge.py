"""Tests the support judge: parser, quote check, calibration pairs, sealed prompt scan and fake client round trip."""
from __future__ import annotations

import dataclasses
import json
import random
from types import SimpleNamespace

import pytest

from cmr.rag.clients import LLMClientError, LLMResponse
from cmr.rag.judge import (
    FLAG_CLIENT_ERROR,
    FLAG_PROMPT_BLOCKED,
    FLAG_QUOTE_MISSING,
    FLAG_QUOTE_NOT_FOUND,
    JudgeResult,
    calibrate,
    change_number,
    finalize_verdict,
    judge_claim,
    make_calibration_pairs,
    parse_judge_output,
    quote_in_passage,
)
from cmr.rag.prompt import JUDGE_INPUT_LEVEL, build_judge_messages, is_valid_deidentified_prompt

PASSAGE = (
    "Late gadolinium enhancement is common in dilated cardiomyopathy.\n"
    "A left ventricular ejection fraction below 35 % after optimal therapy supports primary prevention ICD."
)
CLAIM = "A left ventricular ejection fraction below 35 % supports primary prevention ICD after optimal therapy."


class FakeClient:
    provider = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, prompt, *, model, temperature=0.0, max_tokens=1024):
        assert is_valid_deidentified_prompt(prompt)
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(reply, model, "fake", 0.0, None, None, None, "stop", 200)


def verdict(label, quote="", reason="ok"):
    return json.dumps({"label": label, "quote": quote, "reason": reason})


# --- parser -----------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        '{"label": "supported", "quote": "q", "reason": "r"}',
        '```json\n{"label": "supported", "quote": "q", "reason": "r"}\n```',
        'Sure! Here is the answer:\n{"label": "supported", "quote": "q", "reason": "r"}\nHope it helps.',
        '<think>{"label": "wrong"}</think>{"label": "supported", "quote": "q", "reason": "r"}',
        '```\nnote\n```\n{"other": 1} then {"label": "supported", "quote": "q", "reason": "r"}',
    ],
)
def test_parser_accepts_fences_and_extra_text(text):
    assert parse_judge_output(text)["label"] == "supported"


@pytest.mark.parametrize("text", ["", "no json here", '{"quote": "x"}', "{broken", None])
def test_parser_rejects_invalid(text):
    assert parse_judge_output(text) is None


def test_unknown_label_is_error():
    assert finalize_verdict({"label": "maybe"}, PASSAGE).label == "error"
    assert finalize_verdict(None, PASSAGE).label == "error"
    assert finalize_verdict({"label": 3}, PASSAGE).label == "error"


def test_reason_is_cut_to_30_words():
    reason = " ".join(["w"] * 45)
    result = finalize_verdict({"label": "unsupported", "quote": "", "reason": reason}, PASSAGE)
    assert len(result.reason.split()) == 30 and "reason_truncated" in result.flags


# --- quote check --------------------------------------------------------------

def test_quote_check_ignores_whitespace_differences():
    assert quote_in_passage("dilated   cardiomyopathy.\nA left", PASSAGE)
    assert not quote_in_passage("", PASSAGE)
    assert not quote_in_passage("ejection fraction below 40 %", PASSAGE)


def test_quote_found_keeps_label():
    result = finalize_verdict(
        {"label": "supported", "quote": "ejection fraction below 35 %", "reason": "same"}, PASSAGE
    )
    assert result.label == "supported" and result.flags == ()


def test_quote_not_found_downgrades_to_unsupported():
    result = finalize_verdict({"label": "supported", "quote": "made up text", "reason": "x"}, PASSAGE)
    assert result.label == "unsupported" and FLAG_QUOTE_NOT_FOUND in result.flags
    assert result.raw_label == "supported" and result.quote == ""


def test_supported_without_quote_is_downgraded():
    result = finalize_verdict({"label": "supported", "quote": "", "reason": "x"}, PASSAGE)
    assert result.label == "unsupported" and FLAG_QUOTE_MISSING in result.flags
    assert finalize_verdict({"label": "unsupported", "quote": ""}, PASSAGE).flags == ()


# --- calibration pairs ----------------------------------------------------------

P_A = SimpleNamespace(
    doc_id="doc_a",
    text="LVEF below 35 % after three months of therapy supports an ICD. Native T1 above 1050 ms suggests fibrosis.",
)
P_B = SimpleNamespace(doc_id="doc_b", text="Wall thickness of 15 mm or more in any segment defines hypertrophy.")
P_C = SimpleNamespace(doc_id="doc_a", text="Short.")


def test_change_number_differs_and_keeps_format():
    for seed in range(20):
        changed = change_number("EF below 35 % and T1 of 1050.5 ms", random.Random(seed))
        assert changed != "EF below 35 % and T1 of 1050.5 ms"
    assert change_number("no digits at all in this sentence", random.Random(0)) is None


def test_calibration_pairs_labels_and_content():
    pairs = make_calibration_pairs([P_A, P_B, P_C], random.Random(7))
    assert pairs == make_calibration_pairs([P_A, P_B, P_C], random.Random(7))  # deterministic
    by_label = {label: [p for p in pairs if p[2] == label] for label in ("supported", "unsupported", "contradicted")}
    assert len(by_label["supported"]) == len(by_label["unsupported"]) == len(by_label["contradicted"]) == 2
    for claim, text, _ in by_label["supported"]:
        assert claim in text
    for claim, text, _ in by_label["unsupported"]:
        assert text in (P_A.text, P_B.text, P_C.text) and claim not in text
    for claim, text, _ in by_label["contradicted"]:
        assert claim not in text


def test_calibration_pairs_single_document_has_no_wrong_passage_pair():
    pairs = make_calibration_pairs([P_A], random.Random(1))
    assert {p[2] for p in pairs} == {"supported", "contradicted"}


def test_calibration_pairs_accept_dicts_and_tuples():
    pairs = make_calibration_pairs([{"doc_id": "a", "text": P_A.text}, ("b", P_B.text)], random.Random(2))
    assert len(pairs) == 6


# --- sealed choke point ---------------------------------------------------------

def test_judge_prompt_is_sealed_and_has_only_claim_and_passage():
    prompt = build_judge_messages(CLAIM, PASSAGE)
    assert is_valid_deidentified_prompt(prompt)
    assert prompt.input_level == JUDGE_INPUT_LEVEL
    assert CLAIM in prompt.user_prompt and PASSAGE in prompt.user_prompt
    with pytest.raises(ValueError):
        dataclasses.replace(prompt, user_prompt=prompt.user_prompt + " extra")


@pytest.mark.parametrize(
    "claim, passage",
    [
        ("Call 0912-345-678 about the EF below 35 %.", PASSAGE),
        (CLAIM, PASSAGE + " Contact +886 2 2345 6789."),
        ("patient_12 has EF below 35 %.", PASSAGE),
        ("Study on 2023-03-04 showed EF below 35 %.", PASSAGE),
        ("", PASSAGE),
    ],
)
def test_choke_point_scan_rejects_forbidden_text(claim, passage):
    with pytest.raises(ValueError):
        build_judge_messages(claim, passage)


def test_blocked_prompt_is_never_sent():
    client = FakeClient([verdict("supported")])
    result = judge_claim(client, "Call 0912-345-678 now.", PASSAGE)
    assert result.label == "error" and FLAG_PROMPT_BLOCKED in result.flags
    assert client.prompts == []


# --- fake client round trip -----------------------------------------------------

def test_round_trip_supported():
    client = FakeClient([verdict("supported", "ejection fraction below 35 %", "same threshold")])
    result = judge_claim(client, CLAIM, PASSAGE)
    assert isinstance(result, JudgeResult) and result.label == "supported"
    assert result.quote == "ejection fraction below 35 %"
    assert len(client.prompts) == 1


def test_round_trip_fabricated_quote_downgraded():
    client = FakeClient([f"```json\n{verdict('supported', 'invented evidence')}\n```"])
    result = judge_claim(client, CLAIM, PASSAGE)
    assert result.label == "unsupported" and FLAG_QUOTE_NOT_FOUND in result.flags


def test_retry_on_invalid_output_then_success():
    client = FakeClient(["not json", verdict("unsupported")])
    assert judge_claim(client, CLAIM, PASSAGE, retries=1).label == "unsupported"
    assert len(client.prompts) == 2


def test_invalid_output_after_retries_is_error():
    client = FakeClient(["nope", "still nope"])
    assert judge_claim(client, CLAIM, PASSAGE, retries=1).label == "error"
    assert len(client.prompts) == 2
    client = FakeClient(["nope", verdict("supported", "x")])
    assert judge_claim(client, CLAIM, PASSAGE, retries=0).label == "error"
    assert len(client.prompts) == 1


def test_client_error_is_retried_then_reported():
    client = FakeClient([LLMClientError("boom"), LLMClientError("boom")])
    result = judge_claim(client, CLAIM, PASSAGE, retries=1)
    assert result.label == "error" and FLAG_CLIENT_ERROR in result.flags


def test_calibrate_accuracy_and_confusion():
    pairs = [
        (CLAIM, PASSAGE, "supported"),
        (CLAIM, "Unrelated text about valves.", "unsupported"),
        (CLAIM.replace("35", "55"), PASSAGE, "contradicted"),
    ]
    client = FakeClient(
        [
            verdict("supported", "ejection fraction below 35 %"),
            verdict("unsupported"),
            verdict("partially", "ejection fraction below 35 %"),
        ]
    )
    report = calibrate(client, pairs, model="m")
    assert report.n == 3 and report.accuracy == pytest.approx(1.0)
    assert report.confusion["supported"]["supported"] == 1
    assert report.confusion["contradicted"]["contradicted"] == 1
    assert report.confusion["unsupported"]["unsupported"] == 1
    assert report.to_dict()["n"] == 3
    with pytest.raises(ValueError):
        calibrate(client, [(CLAIM, PASSAGE, "bogus")])
    assert calibrate(client, []).accuracy == 0.0


def test_sanitize_passage_drops_flagged_boilerplate():
    from cmr.rag.judge import sanitize_passage

    text = "Downloaded from http://ahajournals.org by on August 18, 2026. Genetic counselling is recommended for families."
    clean, dropped = sanitize_passage(text)
    assert dropped >= 1
    assert "Downloaded" not in clean and "Genetic counselling" in clean


def test_numbers_missing_flags_changed_number():
    from cmr.rag.judge import numbers_missing

    assert numbers_missing("ICD when LVEF is 35 percent", "ICD when LVEF is 35 percent or less") == []
    assert numbers_missing("ICD when LVEF is 55 percent", "ICD when LVEF is 35 percent or less") == ["55"]


def test_judge_claim_marks_changed_number_as_contradicted():
    client = FakeClient([verdict("supported", "ejection fraction below 35 %")])
    res = judge_claim(client, CLAIM.replace("35", "55"), PASSAGE, model="m")
    assert res.label == "contradicted" and "number_not_in_passage" in res.flags
