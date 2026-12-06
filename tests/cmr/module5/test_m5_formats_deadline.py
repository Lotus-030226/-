"""Module 5 through the Claude (Anthropic messages) format client, and the deadline_s parameter. No network."""
from __future__ import annotations

import json
import sys

import httpx
import pytest

from cmr.module5.generate import DEADLINE_S, generate
from cmr.rag.clients import build_client_for_arm

from conftest import GOOD_A  # noqa: E402

gen_module = sys.modules["cmr.module5.generate"]
A = "a_all_normal.json"
KEY = "sk-local-test-0123456789"


@pytest.fixture
def format_arms(tmp_path):
    path = tmp_path / "arms_formats.yaml"
    path.write_text("""
defaults: {temperature: 0.0, max_tokens: 4096, timeout_s: 600.0, omlx_enable_thinking: false}
providers:
  anthropic: {api_key_env: WEB_LLM_API_KEY}
  openai: {api_key_env: WEB_LLM_API_KEY}
arms:
  CL: {provider: anthropic, place: local_omlx, model: claude-format-model, base_url: "http://127.0.0.1:8000/v1", rag: true}
  OF: {provider: openai, place: local_omlx, model: openai-format-model, base_url: "http://127.0.0.1:8000/v1", rag: true}
  CC: {provider: anthropic, place: custom_api, model: cloud-model, base_url: "https://api.example.com", rag: true}
""", encoding="utf-8")
    return path


def _recording_factory(answer):
    """A factory that builds the real client with an httpx MockTransport. It records every request."""
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return answer(request)

    def factory(arm_cfg, providers, defaults):
        hc = httpx.Client(transport=httpx.MockTransport(handler))
        return build_client_for_arm(arm_cfg, providers, defaults, env={"WEB_LLM_API_KEY": KEY}, use_dotenv=False,
                                    http_client=hc)

    return factory, sent


def _claude_reply(text):
    return lambda req: httpx.Response(200, json={"type": "message", "model": "claude-format-model", "stop_reason": "end_turn",
                                                 "content": [{"type": "text", "text": text}],
                                                 "usage": {"input_tokens": 900, "output_tokens": 300}})


def _openai_reply(text):
    return lambda req: httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})


def test_claude_format_client_runs_module5(fixture_input, index_dir, format_arms):
    factory, sent = _recording_factory(_claude_reply(GOOD_A))
    result = generate(fixture_input(A), index_dir=index_dir, arm="CL", client_factory=factory, config_path=format_arms)
    assert result["status"] == "done", result["note"]
    assert all(c["ok"] for c in result["checks"]) and len(result["checks"]) == 11
    assert "Claude 格式" in result["model"] and "本機" in result["model"]
    assert len(sent) == 1
    req = sent[0]
    assert req.url.path == "/v1/messages" and req.headers["x-api-key"] == KEY
    assert req.headers["anthropic-version"] and req.headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(req.content)
    assert body["system"] and [m["role"] for m in body["messages"]] == ["user"] and body["max_tokens"] > 0
    assert result["prompt"] == f"[system]\n{body['system']}\n\n[user]\n{body['messages'][0]['content']}"


def test_claude_format_retry_keeps_the_rules(fixture_input, index_dir, format_arms):
    replies = iter([GOOD_A.replace(" [1]", "").replace(" [2]", ""), GOOD_A])
    factory, sent = _recording_factory(lambda req: _claude_reply(next(replies))(req))
    result = generate(fixture_input(A), index_dir=index_dir, arm="CL", client_factory=factory, config_path=format_arms)
    assert result["status"] == "done" and "重試 1 次" in result["note"] and len(sent) == 2
    assert "上一版草稿未通過" in json.loads(sent[1].content)["messages"][0]["content"]


def test_openai_format_client_runs_module5(fixture_input, index_dir, format_arms):
    factory, sent = _recording_factory(_openai_reply(GOOD_A))
    result = generate(fixture_input(A), index_dir=index_dir, arm="OF", client_factory=factory, config_path=format_arms)
    assert result["status"] == "done", result["note"]
    assert "OpenAI 格式" in result["model"]
    body = json.loads(sent[0].content)
    assert sent[0].url.path == "/v1/chat/completions" and "chat_template_kwargs" not in body


def test_cloud_custom_arm_needs_allow_cloud(fixture_input, index_dir, format_arms):
    factory, sent = _recording_factory(_claude_reply(GOOD_A))
    result = generate(fixture_input(A), index_dir=index_dir, arm="CC", client_factory=factory, config_path=format_arms)
    assert result["status"] == "failed" and sent == []
    result = generate(fixture_input(A), index_dir=index_dir, arm="CC", client_factory=factory, config_path=format_arms,
                      allow_cloud=True)
    assert result["status"] == "done" and "自訂端點 雲端" in result["model"] and len(sent) == 1
    assert "authorization" not in sent[0].headers  # a cloud endpoint gets x-api-key only


def _slow_client(fake_client_cls, clock, replies, seconds):
    class Slow(fake_client_cls):
        def generate(self, prompt, **kw):
            clock["t"] += seconds
            return super().generate(prompt, **kw)

    return Slow(replies)


@pytest.mark.parametrize("deadline, status, calls", [(None, "failed", 1), (300, "done", 2)])
def test_deadline_parameter_gives_a_slow_model_its_retry(deadline, status, calls, monkeypatch, fixture_input, index_dir,
                                                         arms_config, fake_client_cls, make_factory):
    """A first call of 100 s: the CLI default (80 s) has no time for it; the web default (300 s) also allows the retry."""
    assert DEADLINE_S == 80.0
    clock = {"t": 0.0}
    monkeypatch.setattr(gen_module, "_now", lambda: clock["t"])
    bad = GOOD_A.replace(" [1]", "").replace(" [2]", "")
    client = _slow_client(fake_client_cls, clock, [bad, GOOD_A], 100.0)
    factory, built = make_factory(client)
    kw = {} if deadline is None else {"deadline_s": deadline}
    result = generate(fixture_input(A), index_dir=index_dir, client_factory=factory, config_path=arms_config, **kw)
    assert result["status"] == status, result["note"]
    assert len(client.prompts) == calls
    if deadline is None:
        assert "時間不足" in result["note"] and "時間上限 80 秒" in result["note"]
        assert built[0][0]["timeout_s"] == 80.0
    else:
        assert "重試 1 次" in result["note"] and all(c["ok"] for c in result["checks"])
        assert [round(b[0]["timeout_s"]) for b in built] == [300, 200]  # each call gets the time that is left


def test_retry_is_refused_when_the_deadline_cannot_hold_it(monkeypatch, fixture_input, index_dir, arms_config,
                                                           fake_client_cls, make_factory):
    clock = {"t": 0.0}
    monkeypatch.setattr(gen_module, "_now", lambda: clock["t"])
    bad = GOOD_A.replace(" [1]", "").replace(" [2]", "")
    client = _slow_client(fake_client_cls, clock, [bad, GOOD_A], 150.0)  # the retry needs 1.3 x 150 s; 150 s are left
    factory, _ = make_factory(client)
    result = generate(fixture_input(A), index_dir=index_dir, client_factory=factory, config_path=arms_config,
                      deadline_s=300)
    assert result["status"] == "failed" and "時間上限 300 秒" in result["note"] and len(client.prompts) == 1


@pytest.mark.parametrize("value", [5, 5000, "x", float("nan")])
def test_deadline_out_of_range_is_refused(value, fixture_input, index_dir, arms_config, fake_client_cls, make_factory):
    client = fake_client_cls(GOOD_A)
    factory, built = make_factory(client)
    result = generate(fixture_input(A), index_dir=index_dir, client_factory=factory, config_path=arms_config,
                      deadline_s=value)
    assert result["status"] == "failed" and "deadline_s" in result["note"] and built == []


@pytest.mark.parametrize("value, sent", [(None, 2048), (4096, 4096), (512, 512), (8192, 8192)])
def test_max_tokens_parameter_reaches_the_client(value, sent, fixture_input, index_dir, arms_config, fake_client_cls,
                                                 make_factory):
    client = fake_client_cls(GOOD_A)
    seen: list[int] = []
    orig = client.generate
    client.generate = lambda prompt, **kw: (seen.append(kw["max_tokens"]), orig(prompt, **kw))[1]
    factory, _ = make_factory(client)
    kw = {} if value is None else {"max_tokens": value}
    result = generate(fixture_input(A), index_dir=index_dir, client_factory=factory, config_path=arms_config, **kw)
    assert result["status"] == "done", result["note"]
    assert seen == [sent]


@pytest.mark.parametrize("value", [100, 9000, "x", 1.5, True])
def test_max_tokens_out_of_range_is_refused(value, fixture_input, index_dir, arms_config, fake_client_cls, make_factory):
    client = fake_client_cls(GOOD_A)
    factory, built = make_factory(client)
    result = generate(fixture_input(A), index_dir=index_dir, client_factory=factory, config_path=arms_config,
                      max_tokens=value)
    assert result["status"] == "failed" and "max_tokens" in result["note"] and built == []
