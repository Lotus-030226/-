"""Tests regressions of the round-3 RAG review. No network."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from cmr.aha.metrics import SEGMENT_17_REASON
from cmr.rag import prompt as prompt_mod
from cmr.rag.clients import LLMResponse, build_client_for_arm, register_log_secret
from cmr.rag.corpus import Passage
from cmr.rag.index import HashingEmbedder, RetrievedPassage, VectorIndex, build_index
from cmr.rag.prompt import (
    DeidentifiedPrompt,
    _assert_deidentified_payload,
    build_messages,
    is_valid_deidentified_prompt,
    prepare_case_input,
    scan_prompt_text,
)
from cmr.rag.run import load_arms_config, run_arm

ANON_ID = "case_0123456789ab"


def _case(case_id: str = ANON_ID, **extra: Any) -> dict[str, Any]:
    case: dict[str, Any] = {
        "case_id": case_id,
        "metadata": {"height_cm": 170.0, "weight_kg": 70.0, "spacing_mm": [1.5, 1.5, 10.0]},
        "qc": {"measurement_status": "pass", "aha_status": "pass"},
        "clinical_metrics": {
            "lv_ef_pct": {"value": 28.4, "unit": "%", "status": "pass", "reason": None},
            "lv_edvi_ml_m2": {"value": 140.0, "unit": "mL/m2", "status": "pass", "reason": None},
        },
        "aha17": [],
        "disease_candidates": {
            "decision_status": "review_required",
            "top_candidate": "DCM",
            "candidate_ranking": ["DCM", "NOR"],
            "class_scores": {"DCM": 0.8, "NOR": 0.2},
            "top_margin": 0.6,
            "review_reasons": ["RESEARCH_CANDIDATE_REQUIRES_REVIEW"],
            "limitations": [],
        },
    }
    case.update(extra)
    return case


# --- Step 1: prompt factory and key stay private to build_messages -----------------------------


def test_prompt_factory_and_key_not_exposed_on_module() -> None:
    """Checks that module globals do not expose _make_deidentified_prompt or _PROMPT_KEY, and that a direct build fails."""
    assert not hasattr(prompt_mod, "_make_deidentified_prompt")
    assert not hasattr(prompt_mod, "_PROMPT_KEY")
    assert not hasattr(prompt_mod, "_seal_prompt_fields")
    assert not hasattr(prompt_mod, "_init_prompt_api")

    with pytest.raises(ValueError, match="build_messages"):
        DeidentifiedPrompt(
            system_prompt="sys",
            user_prompt="user",
            anon_id=ANON_ID,
            input_level="measurements_only",
            is_rag=False,
            _seal="a" * 64,
        )

    prompt = build_messages(_case(), input_level="measurements_only")
    assert is_valid_deidentified_prompt(prompt)


# --- Step 2: type(x) is str in every check that guards the scan --------------------------------


def test_str_subclass_rejected_by_prompt_and_scan_guards() -> None:
    """Checks that a str subclass fails prompt validation, payload checks and scan_prompt_text."""

    class EvilStr(str):
        pass

    for attr in ("system_prompt", "user_prompt", "anon_id", "input_level", "_seal"):
        tampered = build_messages(_case(), input_level="measurements_only")
        object.__setattr__(tampered, attr, EvilStr(getattr(tampered, attr)))
        assert not is_valid_deidentified_prompt(tampered)

    with pytest.raises(ValueError, match="plain str"):
        scan_prompt_text(EvilStr("sys"), "user")
    with pytest.raises(ValueError, match="plain str"):
        scan_prompt_text("sys", EvilStr("user"))

    bad_val = _case()
    bad_val["qc"]["measurement_status"] = EvilStr("pass")
    with pytest.raises(ValueError, match="plain string"):
        build_messages(bad_val, input_level="measurements_only")

    bad_key = _case()
    bad_key["qc"][EvilStr("extra_key")] = "ok"
    with pytest.raises(ValueError, match="plain string"):
        build_messages(bad_key, input_level="measurements_only")

    bad_id = _case(EvilStr(ANON_ID))
    with pytest.raises(ValueError, match="plain string"):
        build_messages(bad_id, input_level="measurements_only")

    with pytest.raises(ValueError, match="input_level"):
        build_messages(_case(), input_level=EvilStr("measurements_only"))

    bad_passage = RetrievedPassage(
        passage_id="doc_p001_c00",
        doc_id="doc",
        source_file="doc.txt",
        page=1,
        heading="Test",
        text=EvilStr("Clean guideline text."),
        score=0.9,
    )
    with pytest.raises(ValueError, match="plain strings"):
        build_messages(_case(), input_level="measurements_only", retrieved_passages=[bad_passage])


# --- Step 3: build-index reports scan hits; run_arm drops odd retrieved passages ---------------


def test_build_index_reports_scan_hits_without_aborting(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Checks that build_index scans all passages, reports hits in the manifest and log, and finishes the build."""
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "guide.txt").write_text(
        "\f".join(
            [
                "1. Dilated Ventricle\nSeverely reduced LV ejection fraction below 40 percent supports DCM.",
                "2. Case Example\nIn Patient 1, maximal wall thickness reached 18 mm on cine CMR.",
            ]
        ),
        encoding="utf-8",
    )

    index_dir = tmp_path / "index"
    with caplog.at_level(logging.WARNING, logger="cmr.rag"):
        summary = build_index(
            corpus_dir,
            index_dir,
            embedder=HashingEmbedder(dim=128),
            min_tokens=5,
            max_tokens=60,
            overlap_tokens=2,
            overwrite=True,
        )

    assert summary["n_passages"] == 2
    assert summary["n_scan_hits"] == 1
    assert len(summary["scan_hits"]) == 1
    hit = summary["scan_hits"][0]
    assert hit["passage_id"] == "guide_p002_c00"
    assert hit["counts"]["patient_id"] == 1

    manifest = json.loads((index_dir / "index_manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_scan_hits"] == 1
    assert manifest["scan_hits"] == summary["scan_hits"]
    assert "guide_p002_c00" in caplog.text
    assert "Patient 1" not in caplog.text


def test_run_arm_drops_odd_passage_and_logs_id_without_aborting(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Checks that run_arm scans retrieved passages only, drops one odd passage, logs its id and finishes."""
    embedder = HashingEmbedder(dim=256)
    index = VectorIndex(tmp_path / "idx", embedder=embedder)
    index.upsert_passages(
        [
            Passage(
                passage_id="guide_p001_c00",
                doc_id="guide",
                source_file="guide.txt",
                page=1,
                heading="Dilated LV",
                chunk_index=0,
                token_count=12,
                text="Severely reduced LV ejection fraction with dilated left ventricle indicates DCM.",
            ),
            Passage(
                passage_id="guide_p002_c00",
                doc_id="guide",
                source_file="guide.txt",
                page=2,
                heading="Example",
                chunk_index=0,
                token_count=14,
                text="Patient 1 had severely reduced LV ejection fraction with dilated left ventricle.",
            ),
            Passage(
                passage_id="guide_p003_c00",
                doc_id="guide",
                source_file="guide.txt",
                page=3,
                heading="Unrelated",
                chunk_index=0,
                token_count=6,
                text="Xylophone banana zebra Patient 99.",
            ),
        ]
    )

    cases_jsonl = tmp_path / "cases.jsonl"
    cases_jsonl.write_text(json.dumps(_case(ANON_ID)) + "\n", encoding="utf-8")

    class CheckingClient:
        provider = "gemini"

        def __init__(self) -> None:
            self.prompts: list[DeidentifiedPrompt] = []

        def generate(
            self,
            prompt: DeidentifiedPrompt,
            *,
            model: str,
            temperature: float = 0.0,
            max_tokens: int = 1024,
        ) -> LLMResponse:
            assert is_valid_deidentified_prompt(prompt)
            assert sum(scan_prompt_text(prompt.system_prompt, prompt.user_prompt).values()) == 0
            self.prompts.append(prompt)
            return LLMResponse(
                text=json.dumps(
                    {
                        "candidates": [
                            {
                                "name": "DCM",
                                "rationale": "LV EF 28.4%.",
                                "case_evidence": ["lv_ef_pct=28.4%"],
                                "citations": ["guide_p001_c00"],
                            }
                        ],
                        "suggested_followups": [],
                        "caveats": [],
                    }
                ),
                model=model,
                provider="gemini",
                latency_s=0.05,
                input_tokens=50,
                output_tokens=20,
                total_tokens=70,
                finish_reason="STOP",
                status_code=200,
            )

        def list_models(self) -> list[str]:
            return ["test-model"]

    cfg = {
        "defaults": {"temperature": 0.0, "max_tokens": 256, "top_k": 2},
        "providers": {},
        "arms": {"C": {"provider": "gemini", "place": "gemini_api", "model": "test-model", "rag": True}},
    }
    stub = CheckingClient()
    runs_dir = tmp_path / "runs"
    with caplog.at_level(logging.WARNING, logger="cmr.rag"):
        res = run_arm(
            "C",
            cases_jsonl,
            out_dir=runs_dir,
            arms_config=cfg,
            input_level="measurements_only",
            vector_index=index,
            client=stub,
            top_k=2,
            env={},
            use_dotenv=False,
        )

    assert res["n_written"] == 1
    assert res["n_errors"] == 0
    assert len(stub.prompts) == 1
    assert "guide_p001_c00" in stub.prompts[0].user_prompt
    assert "guide_p002_c00" not in stub.prompts[0].user_prompt
    assert "Patient 1" not in stub.prompts[0].user_prompt

    assert "guide_p002_c00" in caplog.text
    assert "guide_p003_c00" not in caplog.text
    assert "Patient 1" not in caplog.text

    row = json.loads((runs_dir / "C_measurements_only.jsonl").read_text(encoding="utf-8").strip())
    assert row["retrieved_passage_ids"] == ["guide_p001_c00"]
    assert row["dropped_passage_ids"] == ["guide_p002_c00"]
    assert row["error"] is None


# --- Step 4: reply parser skips pre-parse redact and masks only secrets >= 8 chars -------------


def test_reply_parser_skips_pre_parse_redact_and_masks_only_long_secrets(tmp_path: Path) -> None:
    """Checks reply parsing and masking.

    - Reply parsing runs before masking.
    - The code masks only registered secrets of 8 or more chars.
    - The code sets a flag when it masks.
    """
    short_secret = "abcd"
    long_secret = "AIzaSy-REPLY-SECRET-8899"
    register_log_secret(short_secret)
    register_log_secret(long_secret)

    id1 = "case_aaaa11112222"
    id2 = "case_bbbb33334444"
    cases_jsonl = tmp_path / "cases.jsonl"
    cases_jsonl.write_text(
        json.dumps(_case(id1)) + "\n" + json.dumps(_case(id2)) + "\n",
        encoding="utf-8",
    )

    clean_rationale = "Basic cardiac MRI shows Bearer of dilated phenotype; key=lv_ef and note abcd."
    leaked_rationale = f"Dilated LV with echoed token {long_secret}."

    class ReplyClient:
        provider = "gemini"

        def generate(
            self,
            prompt: DeidentifiedPrompt,
            *,
            model: str,
            temperature: float = 0.0,
            max_tokens: int = 1024,
        ) -> LLMResponse:
            rationale = clean_rationale if prompt.anon_id == id1 else leaked_rationale
            return LLMResponse(
                text=json.dumps(
                    {
                        "candidates": [
                            {
                                "name": "DCM",
                                "rationale": rationale,
                                "case_evidence": ["lv_ef_pct=28.4%"],
                                "citations": [],
                            }
                        ],
                        "suggested_followups": [],
                        "caveats": [],
                    }
                ),
                model=model,
                provider="gemini",
                latency_s=0.05,
                input_tokens=40,
                output_tokens=20,
                total_tokens=60,
                finish_reason="STOP",
                status_code=200,
            )

        def list_models(self) -> list[str]:
            return ["test-model"]

    cfg = {
        "defaults": {"temperature": 0.0, "max_tokens": 256},
        "providers": {},
        "arms": {"A": {"provider": "gemini", "place": "gemini_api", "model": "test-model", "rag": False}},
    }
    runs_dir = tmp_path / "runs"
    run_arm(
        "A",
        cases_jsonl,
        out_dir=runs_dir,
        arms_config=cfg,
        input_level="measurements_only",
        client=ReplyClient(),
        env={},
        use_dotenv=False,
    )

    rows = [
        json.loads(line)
        for line in (runs_dir / "A_measurements_only.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {row["anon_id"]: row for row in rows}

    r1 = by_id[id1]
    assert r1["valid_json"] and r1["schema_valid"]
    assert r1["redacted"] is False
    assert r1["parsed"]["candidates"][0]["rationale"] == clean_rationale
    assert "[REDACTED]" not in r1["raw_response"]

    r2 = by_id[id2]
    assert r2["valid_json"] and r2["schema_valid"]
    assert r2["redacted"] is True
    assert long_secret not in r2["raw_response"]
    assert long_secret not in json.dumps(r2["parsed"])
    assert "[REDACTED]" in r2["raw_response"]
    assert "[REDACTED]" in r2["parsed"]["candidates"][0]["rationale"]


# --- Step 5: error path never prints a raw id from dict keys -----------------------------------


def test_error_path_never_prints_raw_id_from_dict_keys() -> None:
    """Checks that the code rejects raw patient IDs in dict keys or error paths and never echoes them."""
    c1 = _case()
    c1["extra"] = {"patient101": {"Group": "DCM"}}
    with pytest.raises(ValueError, match="Raw patient identifier") as exc1:
        build_messages(c1, input_level="measurements_only")
    assert "patient101" not in str(exc1.value)

    c2 = _case()
    c2["extra"] = {"SC-HF-I-01": {"note": "clean"}}
    with pytest.raises(ValueError, match="Raw patient identifier") as exc2:
        build_messages(c2, input_level="measurements_only")
    assert "SC-HF-I-01" not in str(exc2.value)

    with pytest.raises(ValueError, match="Forbidden label key") as exc3:
        _assert_deidentified_payload({"Group": "DCM"}, path="case.patient042.SC-N-02")
    assert "patient042" not in str(exc3.value)
    assert "SC-N-02" not in str(exc3.value)


# --- Step 6: place: local_omlx accepts only loopback base_url ----------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://192.168.1.50:8000/v1",
        "https://api.example.com/v1",
        "http://localhost.evil.com:8000/v1",
        "http://127.0.0.1.evil.com:8000/v1",
        "http://127.0.0.1@evil.com:8000/v1",
        "http://0.0.0.0:8000/v1",
        "ftp://127.0.0.1:8000/v1",
    ],
)
def test_local_omlx_rejects_non_loopback_base_url_before_request(bad_url: str) -> None:
    """Checks that place: local_omlx rejects any non-loopback base_url before it creates a client."""
    providers = {
        "omlx": {
            "base_url_env": "OMLX_BASE_URL",
            "default_base_url": "http://127.0.0.1:8000/v1",
            "api_key_env": "OMLX_API_KEY",
        }
    }
    arm_cfg = {"provider": "omlx", "place": "local_omlx", "model": "local-model", "rag": False}
    with pytest.raises(ValueError, match="loopback"):
        build_client_for_arm(
            arm_cfg,
            providers,
            {},
            env={"OMLX_BASE_URL": bad_url},
            use_dotenv=False,
        )


@pytest.mark.parametrize(
    "good_url",
    [
        "http://127.0.0.1:8000/v1",
        "http://[::1]:8000/v1",
        "http://localhost:8000/v1",
    ],
)
def test_local_omlx_accepts_loopback_base_urls(good_url: str) -> None:
    """Checks that place: local_omlx accepts 127.0.0.1, ::1 and localhost base URLs."""
    httpx = pytest.importorskip("httpx")
    providers = {
        "omlx": {
            "base_url_env": "OMLX_BASE_URL",
            "default_base_url": "http://127.0.0.1:8000/v1",
            "api_key_env": "OMLX_API_KEY",
        }
    }
    arm_cfg = {"provider": "omlx", "place": "local_omlx", "model": "local-model", "rag": False}
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={}))) as hc:
        client = build_client_for_arm(
            arm_cfg,
            providers,
            {},
            env={"OMLX_BASE_URL": good_url},
            use_dotenv=False,
            http_client=hc,
        )
    assert client.base_url == good_url.rstrip("/")


# --- Step 7: _short_text on aha17 and classifier text fields -----------------------------------


def test_prepare_case_input_applies_short_text_to_aha17_and_classifier_fields() -> None:
    """Checks that prepare_case_input filters long and non-string values on aha17 and classifier fields."""
    case = _case(
        aha17=[
            {
                "segment_id": 1,
                "segment_name": "a" * 201,
                "level": {"bad": "level"},
                "status": 123,
                "thickness_ED_median_mm": 7.5,
                "thickness_ES_median_mm": 9.0,
                "wall_thickening_pct": 20.0,
            },
            {
                "segment_id": 2,
                "segment_name": "basal_anteroseptal",
                "level": "basal",
                "status": "pass",
                "thickness_ED_median_mm": 8.0,
                "thickness_ES_median_mm": 10.0,
                "wall_thickening_pct": 25.0,
            },
            {
                "segment_id": 17,
                "segment_name": "z" * 201,
                "level": "apical_cap",
                "status": "unavailable",
                "reason": "r" * 201,
            },
        ],
    )
    case["disease_candidates"]["decision_status"] = "d" * 201
    case["disease_candidates"]["review_reasons"] = [
        "RESEARCH_CANDIDATE_REQUIRES_REVIEW",
        "x" * 201,
        {"nested": "bad"},
        42,
    ]

    payload = prepare_case_input(case, input_level="with_classifier")
    by_seg = {row["segment_id"]: row for row in payload["aha17"]}

    assert by_seg[1]["segment_name"] is None
    assert by_seg[1]["level"] is None
    assert by_seg[1]["status"] is None

    assert by_seg[2]["segment_name"] == "basal_anteroseptal"
    assert by_seg[2]["level"] == "basal"
    assert by_seg[2]["status"] == "pass"

    assert by_seg[17]["segment_name"] is None
    assert by_seg[17]["level"] == "apical_cap"
    assert by_seg[17]["status"] == "unavailable"
    assert by_seg[17]["reason"] == SEGMENT_17_REASON

    clf = payload["classifier_candidates"]
    assert clf["decision_status"] is None
    assert clf["review_reasons"] == ["RESEARCH_CANDIDATE_REQUIRES_REVIEW"]


# --- Step 8: paired comparison named rag_gemini_carbon ------------------------------------------


def test_arms_config_uses_rag_gemini_carbon_comparison() -> None:
    """Checks that configs/rag_arms.yaml names the E vs F paired comparison rag_gemini_carbon."""
    cfg = load_arms_config()
    paired = {item["name"]: (item["arm_a"], item["arm_b"]) for item in cfg["paired_comparisons"]}
    assert "rag_gemini_flash" not in paired
    assert paired.get("rag_gemini_carbon") == ("E", "F")


# --- Review 3b: proxy environment must not capture local oMLX traffic --------------------------


def test_local_omlx_client_ignores_proxy_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that a shell HTTP_PROXY does not route 127.0.0.1 traffic (prompt and key) through a proxy."""
    httpx = pytest.importorskip("httpx")
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://proxy.invalid:3128")
    providers = {"omlx": {"api_key_env": "OMLX_API_KEY", "default_base_url": "http://127.0.0.1:8000/v1"}}
    client = build_client_for_arm(
        {"provider": "omlx", "place": "local_omlx", "model": "m", "rag": False},
        providers,
        {},
        env={"OMLX_API_KEY": "k" * 12},
        use_dotenv=False,
    )
    transport = client._client._transport_for_url(httpx.URL("http://127.0.0.1:8000/v1/chat/completions"))
    assert not isinstance(transport, httpx.HTTPTransport) or getattr(transport, "_pool", None).__class__.__name__ != "HTTPProxy"
    assert "Proxy" not in type(getattr(transport, "_pool", transport)).__name__


def test_omlx_provider_without_place_still_requires_loopback() -> None:
    """Checks that an omlx arm without `place` still gets the loopback base_url check."""
    providers = {"omlx": {"api_key_env": "OMLX_API_KEY", "default_base_url": "http://127.0.0.1:8000/v1"}}
    with pytest.raises(ValueError, match="loopback"):
        build_client_for_arm(
            {"provider": "omlx", "model": "m", "rag": False},
            providers,
            {},
            env={"OMLX_BASE_URL": "http://example.com/v1"},
            use_dotenv=False,
        )


def test_local_omlx_request_turns_thinking_off_by_default_and_can_turn_it_on() -> None:
    """Checks that local thinking models do not spend the token cap on reasoning text unless the arm asks for it."""
    httpx = pytest.importorskip("httpx")
    seen: list[dict] = []

    def handler(request: "httpx.Request") -> "httpx.Response":
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}], "usage": {}, "model": "m"},
        )

    providers = {"omlx": {"api_key_env": "OMLX_API_KEY", "default_base_url": "http://127.0.0.1:8000/v1"}}
    prompt = build_messages(_case(), input_level="measurements_only")
    for arm_extra, expected in (({}, False), ({"enable_thinking": True}, True)):
        client = build_client_for_arm(
            {"provider": "omlx", "place": "local_omlx", "model": "m", "rag": False, **arm_extra},
            providers,
            {},
            env={"OMLX_API_KEY": "k" * 12},
            use_dotenv=False,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        client.generate(prompt, model="m", max_tokens=16)
        assert seen[-1]["chat_template_kwargs"] == {"enable_thinking": expected}
