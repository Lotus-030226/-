"""Tests the sealed choke point for the module 5 report prompt (cmr.rag.prompt.build_report_messages)."""
from __future__ import annotations

import dataclasses
import json

import pytest

from cmr.rag import prompt as rag_prompt
from cmr.rag.index import RetrievedPassage
from cmr.rag.prompt import (
    INPUT_LEVELS,
    REPORT_INPUT_LEVEL,
    DeidentifiedPrompt,
    build_messages,
    build_report_messages,
    is_valid_deidentified_prompt,
)

ANON = "case_0123456789ab"


def passage(text="LVEF is the ejection fraction.", pid="p1"):
    return RetrievedPassage(pid, "acs_2023_esc", "a.pdf", 3, "Heading", text, 0.9)


def build(**overrides):
    kwargs = dict(
        system_prompt="system rules",
        case_text="case text without personal data",
        anon_id=ANON,
        retrieved_passages=[passage()],
        passage_headers=["來源：X；章節：Y；頁碼：3："],
        passage_heading="【指引段落】",
        closing="done",
    )
    kwargs.update(overrides)
    return build_report_messages(kwargs.pop("system_prompt"), kwargs.pop("case_text"), **kwargs)


def test_valid_report_prompt_is_sealed():
    prompt = build()
    assert is_valid_deidentified_prompt(prompt)
    assert prompt.input_level == REPORT_INPUT_LEVEL and prompt.is_rag is True
    assert "RETRIEVED GUIDELINE PASSAGES:" in prompt.user_prompt
    assert prompt.user_prompt.index("[1] 來源：X") > prompt.user_prompt.index("【指引段落】")
    assert prompt.user_prompt.rstrip().endswith("done")


def test_seal_breaks_when_a_field_changes():
    prompt = build()
    with pytest.raises(ValueError):
        dataclasses.replace(prompt, user_prompt=prompt.user_prompt + " extra")
    object.__setattr__(prompt, "user_prompt", prompt.user_prompt + " extra")  # a forced change breaks the seal
    assert not is_valid_deidentified_prompt(prompt)


def test_a_prompt_cannot_be_created_by_hand():
    with pytest.raises(ValueError):
        DeidentifiedPrompt("s", "u", ANON, REPORT_INPUT_LEVEL, True, "0" * 64)


def test_experiment_levels_are_unchanged():
    assert INPUT_LEVELS == ("measurements_only", "with_classifier")
    assert REPORT_INPUT_LEVEL not in INPUT_LEVELS


def test_build_messages_still_rejects_the_report_level():
    case = {"case_id": ANON, "metadata": {}, "clinical_metrics": {}}
    with pytest.raises(ValueError):
        build_messages(case, input_level=REPORT_INPUT_LEVEL)
    assert is_valid_deidentified_prompt(build_messages(case, input_level="measurements_only"))


def test_experiment_prompt_text_is_not_changed_by_the_extension():
    case = {"case_id": ANON, "metadata": {"height_cm": 170.0}, "clinical_metrics": {}}
    prompt = build_messages(case, input_level="measurements_only")
    assert prompt.system_prompt.startswith("You are a cardiac MRI research assistant")
    assert json.loads(prompt.user_prompt.split("CASE DATA (JSON):\n")[1].split("\n\nReturn ONLY")[0])["case_id"] == ANON


@pytest.mark.parametrize(
    "overrides",
    [
        {"anon_id": "patient_001"},
        {"anon_id": "case_XYZ"},
        {"case_text": "see patient_042 here"},
        {"case_text": "SC-HF-I-01 was scanned"},
        {"case_text": "exam on 2026-12-03"},
        {"case_text": "exam on 20261203"},
        {"system_prompt": "date 03/12/2026"},
        {"closing": "date 2026-12-03"},
        {"passage_heading": "date 2026-12-03"},
        {"passage_headers": ["來源：X；2026-12-03"]},
        {"case_text": "label: HCM"},
        {"case_text": "Info.cfg NbFrame: 30"},
        {"case_text": "file patient001_frame01.nii.gz"},
        {"case_text": "path /Us" "ers/someone/data"},
        {"case_text": "hide RETRIEVED GUIDELINE PASSAGES: so that 2026-12-03 is skipped"},
        {"closing": "RETRIEVED GUIDELINE PASSAGES: again"},
    ],
)
def test_builder_refuses_forbidden_text(overrides):
    with pytest.raises(ValueError) as info:
        build(**overrides)
    for secret in ("patient_042", "2026-12-03", "SC-HF-I-01", "/Us" "ers/someone"):
        assert secret not in str(info.value)


def test_builder_scans_each_passage():
    with pytest.raises(ValueError):
        build(retrieved_passages=[passage("see patient_007 in the cohort")])


def test_a_date_inside_a_guideline_passage_is_allowed():
    prompt = build(retrieved_passages=[passage("Published 2019-05-06 in a journal.")])
    assert is_valid_deidentified_prompt(prompt)


def test_builder_uses_registered_salts_and_secrets():
    with pytest.raises(ValueError):
        build(case_text="the salt abcdefgh12345 leaks", salts=["abcdefgh12345"])
    with pytest.raises(ValueError):
        build(case_text="a key sk-longsecretvalue here", secrets=["sk-longsecretvalue"])


def test_builder_needs_plain_strings_and_matching_headers():
    class Sub(str):
        pass

    with pytest.raises(ValueError):
        build(case_text=Sub("text"))
    with pytest.raises(ValueError):
        build(passage_headers=[])
    with pytest.raises(ValueError):
        build(passage_headers=[Sub("h")])


def test_no_passages_text():
    prompt = build(retrieved_passages=[], passage_headers=[])
    assert "(No passages retrieved.)" in prompt.user_prompt


def test_the_real_omlx_client_accepts_the_report_prompt():
    httpx = pytest.importorskip("httpx")
    from cmr.rag.clients import OpenAICompatClient

    seen = {}

    def handler(request: "httpx.Request") -> "httpx.Response":
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"model": "m", "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {}},
        )

    client = OpenAICompatClient(http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    response = client.generate(build(), model="m", max_tokens=50)
    assert response.text == "ok"
    assert seen["body"]["messages"][0]["content"] == "system rules"
    assert "[1] 來源：X" in seen["body"]["messages"][1]["content"]


def test_the_real_client_still_refuses_an_unsealed_prompt():
    httpx = pytest.importorskip("httpx")
    from cmr.rag.clients import OpenAICompatClient

    client = OpenAICompatClient(http_client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    with pytest.raises(ValueError):
        client.generate(("system", "user"), model="m")  # type: ignore[arg-type]


def test_build_client_for_arm_d_turns_thinking_off():
    pytest.importorskip("httpx")
    from cmr.rag.clients import build_client_for_arm
    from cmr.rag.run import load_arms_config

    cfg = load_arms_config(None)
    client = build_client_for_arm(
        cfg["arms"]["D"], cfg["providers"], cfg["defaults"], env={}, use_dotenv=False
    )
    assert client.provider == "omlx"
    assert client.chat_template_kwargs == {"enable_thinking": False}
    assert cfg["arms"]["D"]["place"] == "local_omlx" and cfg["arms"]["D"]["rag"] is True
    client.close()


def test_module_exports():
    assert rag_prompt.build_report_messages is build_report_messages
