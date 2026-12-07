"""Tests the OpenAI format and Claude (Anthropic messages) format clients against fake local HTTP servers."""
from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

import pytest

from cmr.rag.clients import (
    ANTHROPIC_VERSION,
    AnthropicClient,
    LLMClientError,
    OpenAIFormatClient,
    build_client_for_arm,
    validate_custom_base_url,
)
from cmr.rag.prompt import build_messages, deidentify_case

KEY = "sk-test-fake-0123456789abcdef"


def _prompt():
    case = {
        "schema_version": "2.0",
        "case_id": "patient042",
        "metadata": {"height_cm": 170.0, "weight_kg": 70.0, "spacing_mm": [1.5, 1.5, 10.0]},
        "qc": {"measurement_status": "pass", "aha_status": "pass"},
        "clinical_metrics": {"lv_ef_pct": {"value": 55.0, "unit": "%", "status": "pass", "reason": None}},
        "aha17": [],
    }
    _, clean = deidentify_case(case, salt="format-test-salt")
    return build_messages(clean, input_level="measurements_only")


class _Server:
    """Runs a fake HTTP server on 127.0.0.1. It records each request and answers with handler(method, path, query)."""

    def __init__(self, answer: Callable[[str, str, dict[str, list[str]], dict[str, Any] | None], tuple[int, Any]]):
        self.requests: list[dict[str, Any]] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def _do(self, method: str) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n)) if n else None
                parts = urlsplit(self.path)
                outer.requests.append({"method": method, "path": parts.path, "query": parse_qs(parts.query),
                                       "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
                status, payload = answer(method, parts.path, parse_qs(parts.query), body)
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                self._do("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._do("POST")

            def log_message(self, *_: Any) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_Server":
        self.thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _openai_answer(method, path, query, body):
    if path == "/v1/models":
        return 200, {"object": "list", "data": [{"id": "m-b"}, {"id": "m-a"}]}
    return 200, {"model": body["model"], "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13}}


def _anthropic_answer(method, path, query, body):
    if path == "/v1/models":
        after = (query.get("after_id") or [None])[0]
        if after is None:
            return 200, {"data": [{"id": "c-1"}, {"id": "c-2"}], "has_more": True, "last_id": "c-2"}
        return 200, {"data": [{"id": "c-3"}], "has_more": False, "last_id": "c-3"}
    return 200, {"type": "message", "model": body["model"], "stop_reason": "end_turn",
                 "content": [{"type": "thinking", "thinking": "hidden"}, {"type": "text", "text": "OK"}],
                 "usage": {"input_tokens": 20, "output_tokens": 3}}


def test_openai_format_request_shape():
    with _Server(_openai_answer) as srv:
        client = OpenAIFormatClient(base_url=srv.url + "/v1", api_key=KEY, max_retries=0)
        res = client.generate(_prompt(), model="m-a", max_tokens=64)
        assert res.text == "OK" and res.provider == "openai" and res.total_tokens == 13
        assert sorted(client.list_models()) == ["m-a", "m-b"]
        client.close()
    post = srv.requests[0]
    assert post["path"] == "/v1/chat/completions"
    assert post["headers"]["authorization"] == f"Bearer {KEY}" and "x-api-key" not in post["headers"]
    assert [m["role"] for m in post["body"]["messages"]] == ["system", "user"]
    assert "chat_template_kwargs" not in post["body"]  # a strict server refuses unknown fields
    assert srv.requests[1]["path"] == "/v1/models"


def test_claude_format_request_shape_and_model_pages():
    with _Server(_anthropic_answer) as srv:
        client = AnthropicClient(base_url=srv.url, api_key=KEY, max_retries=0)  # the client adds /v1
        res = client.generate(_prompt(), model="c-1", max_tokens=128)
        assert res.text == "OK"  # the thinking block is not part of the answer
        assert res.finish_reason == "end_turn" and res.total_tokens == 23 and res.provider == "anthropic"
        assert client.list_models() == ["c-1", "c-2", "c-3"]
        client.close()
    post = srv.requests[0]
    assert post["path"] == "/v1/messages"
    h = post["headers"]
    assert h["x-api-key"] == KEY and h["anthropic-version"] == ANTHROPIC_VERSION
    assert "authorization" not in h  # send_bearer is off by default
    b = post["body"]
    assert b["max_tokens"] == 128 and isinstance(b["system"], str) and b["system"]
    assert [m["role"] for m in b["messages"]] == ["user"]
    pages = [r for r in srv.requests if r["path"] == "/v1/models"]
    assert len(pages) == 2 and pages[0]["query"]["limit"] == ["1000"] and pages[1]["query"]["after_id"] == ["c-2"]


def test_claude_format_needs_positive_max_tokens():
    client = AnthropicClient(base_url="http://127.0.0.1:9", api_key=KEY, max_retries=0)
    with pytest.raises(ValueError, match="max_tokens"):
        client.generate(_prompt(), model="c", max_tokens=0)
    client.close()


@pytest.mark.parametrize("fmt", ["openai", "anthropic"])
def test_401_error_hides_the_key(fmt, caplog):
    def deny(method, path, query, body):
        return 401, {"error": {"message": f"bad key {KEY}"}}

    with caplog.at_level(logging.DEBUG, logger="cmr.rag"), _Server(deny) as srv:
        client = (OpenAIFormatClient(base_url=srv.url + "/v1", api_key=KEY, max_retries=0) if fmt == "openai"
                  else AnthropicClient(base_url=srv.url, api_key=KEY, max_retries=0))
        with pytest.raises(LLMClientError) as exc:
            client.generate(_prompt(), model="m", max_tokens=16)
        with pytest.raises(LLMClientError):
            client.list_models()
        client.close()
    assert "HTTP 401" in str(exc.value) and KEY not in str(exc.value)
    assert KEY not in caplog.text


@pytest.mark.parametrize("fmt", ["openai", "anthropic"])
def test_build_client_for_loopback_arm(fmt):
    answer = _openai_answer if fmt == "openai" else _anthropic_answer
    with _Server(answer) as srv:
        arm = {"provider": fmt, "place": "local_omlx", "base_url": srv.url + "/v1", "max_retries": 0}
        client = build_client_for_arm(arm, {fmt: {"api_key_env": "K"}}, {}, env={"K": KEY}, use_dotenv=False)
        assert client.generate(_prompt(), model="m", max_tokens=32).text == "OK"
        client.close()
    h = srv.requests[0]["headers"]
    if fmt == "anthropic":
        assert h["x-api-key"] == KEY and h["authorization"] == f"Bearer {KEY}"  # loopback also gets Bearer
    else:
        assert h["authorization"] == f"Bearer {KEY}"


@pytest.mark.parametrize("url,local", [("http://127.0.0.1:8000/v1", True), ("http://localhost:1/v1", True),
                                       ("https://api.example.com/v1", False)])
def test_custom_url_rule(url, local):
    assert validate_custom_base_url(url) is local


@pytest.mark.parametrize("url", ["http://api.example.com/v1", "ftp://127.0.0.1/", "https://u:p@api.example.com", ""])
def test_custom_url_refused(url):
    with pytest.raises(ValueError):
        validate_custom_base_url(url)


def test_cloud_custom_arm_is_https_only_and_not_local_omlx():
    with pytest.raises(ValueError):
        build_client_for_arm({"provider": "anthropic", "place": "custom_api", "base_url": "http://api.example.com"},
                             {}, {}, env={}, use_dotenv=False)
    with pytest.raises(ValueError):
        build_client_for_arm({"provider": "openai", "place": "local_omlx", "base_url": "https://api.example.com/v1"},
                             {}, {}, env={}, use_dotenv=False)
    client = build_client_for_arm({"provider": "anthropic", "place": "custom_api", "base_url": "https://api.example.com"},
                                  {}, {}, env={}, use_dotenv=False)
    assert isinstance(client, AnthropicClient) and client.send_bearer is False
    client.close()


def test_claude_format_thinking_is_off_only_for_a_local_server():
    with _Server(_anthropic_answer) as srv:
        client = AnthropicClient(base_url=srv.url, api_key=KEY, max_retries=0, disable_thinking=True)
        client.generate(_prompt(), model="c-1", max_tokens=64)
        client.close()
        plain = AnthropicClient(base_url=srv.url, api_key=KEY, max_retries=0)
        plain.generate(_prompt(), model="c-1", max_tokens=64)
        plain.close()
    assert srv.requests[0]["body"]["thinking"] == {"type": "disabled"}
    assert "thinking" not in srv.requests[1]["body"]
    local = build_client_for_arm({"provider": "anthropic", "place": "local_omlx", "base_url": "http://127.0.0.1:8000/v1"},
                                 {}, {}, env={}, use_dotenv=False)
    assert local.disable_thinking is True
    local.close()
    cloud = build_client_for_arm({"provider": "anthropic", "place": "custom_api", "base_url": "https://api.example.com"},
                                 {}, {}, env={}, use_dotenv=False)
    assert cloud.disable_thinking is False
    cloud.close()
