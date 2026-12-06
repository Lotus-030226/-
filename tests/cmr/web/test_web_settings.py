"""Settings API: modes persist, keys never come back, local URL check, model list and connection test."""
from __future__ import annotations

import json
import stat

import pytest

from cmr.web import settings as st

KEY = "AIzaSyTESTKEY-0123456789abcd"


def _put(client, body):
    return client.put("/api/v1/settings", data=json.dumps(body), content_type="application/json")


@pytest.mark.parametrize("mode,extra", [
    ("omlx", {"omlx": {"model": "m-omlx"}}),
    ("ollama", {"ollama": {"model": "llama3.2"}}),
    ("gemini", {"gemini": {"api_key": KEY}, "acknowledge_cloud": True}),
    ("none", {}),
])
def test_each_mode_is_saved_and_survives_a_restart(make_app, tmp_path, mode, extra):
    c = make_app().test_client()
    r = _put(c, {"mode": mode, **extra})
    assert r.status_code == 200, r.get_json()
    again = make_app().test_client().get("/api/v1/settings").get_json()  # new app = restart
    assert again["mode"] == mode
    f = tmp_path / "settings" / "settings.json"
    assert stat.S_IMODE(f.stat().st_mode) == 0o600


def test_key_is_never_returned(client, tmp_path):
    r = _put(client, {"mode": "gemini", "gemini": {"api_key": KEY}, "acknowledge_cloud": True})
    for resp in (r, client.get("/api/v1/settings"), client.post("/api/v1/settings/test", json={"mode": "none"})):
        assert KEY not in resp.get_data(as_text=True)
    view = client.get("/api/v1/settings").get_json()
    assert view["gemini"]["key_set"] is True and view["gemini"]["key_prefix"] == KEY[:4]
    text = json.dumps(view)
    assert "api_key" not in text and KEY[4:8] not in text and KEY[-4:] not in text  # the first 4 characters only
    # A PUT without a key, or with the masked display, keeps the stored key; an empty field removes it.
    _put(client, {"mode": "none", "gemini": {"model": "other"}})
    assert client.get("/api/v1/settings").get_json()["gemini"]["key_set"] is True
    _put(client, {"gemini": {"api_key": KEY[:4] + "…********"}})
    assert client.get("/api/v1/settings").get_json()["gemini"]["key_set"] is True
    _put(client, {"gemini": {"api_key": ""}})
    assert client.get("/api/v1/settings").get_json()["gemini"]["key_set"] is False
    assert json.loads((tmp_path / "settings" / "settings.json").read_text())["gemini"]["api_key"] == ""


def test_gemini_needs_the_cloud_acknowledgement(client):
    r = _put(client, {"mode": "gemini", "gemini": {"api_key": KEY}})
    assert r.status_code == 400
    assert "Google" in r.get_json()["error"]["message"]
    assert client.get("/api/v1/settings").get_json()["mode"] == "none"


@pytest.mark.parametrize("url", ["http://10.0.0.5:8000/v1", "http://example.com/v1", "file:///etc/passwd",
                                 "http://host.docker.internal:8000/v1"])
def test_non_local_urls_are_rejected(client, url):
    r = _put(client, {"mode": "omlx", "omlx": {"base_url": url, "model": "m"}})
    assert r.status_code == 400


def test_build_arm_modes(arms):
    ARMS = arms
    s = st.default_settings("template-model")
    assert st.build_arm(s, ARMS) is None
    s["mode"], s["ollama"]["model"] = "ollama", "llama3.2"
    arm = st.build_arm(s, ARMS)
    assert arm["provider"] == "omlx" and arm["place"] == "local_omlx" and arm["rag"] is True
    assert arm["base_url"] == "http://127.0.0.1:11434/v1" and arm["model"] == "llama3.2"
    assert "source_repo" not in arm and ARMS["arms"]["D"]["source_repo"] == "x/y"
    s["mode"] = "gemini"
    arm = st.build_arm(s, ARMS)
    assert arm["provider"] == "gemini" and arm["model"] == st.DEFAULT_GEMINI_MODEL and "base_url" not in arm


def test_client_factory_gets_the_key_from_settings_not_env(monkeypatch, arms):
    ARMS = arms
    monkeypatch.setenv("GEMINI_API_KEY", "ENV-KEY-should-not-be-used")
    s = st.default_settings()
    s["mode"], s["gemini"]["api_key"] = "gemini", KEY
    client = st.make_client_factory(s)(st.build_arm(s, ARMS), ARMS["providers"], ARMS["defaults"])
    try:
        assert client._api_key == KEY
    finally:
        client.close()


def test_connection_test_gives_a_clear_error_when_the_service_is_down(client):
    body = {"mode": "omlx", "omlx": {"base_url": "http://127.0.0.1:9/v1", "model": "m"}}
    out = client.post("/api/v1/settings/test", json=body).get_json()
    assert out["ok"] is False
    assert "無法連線" in out["message"] or "逾時" in out["message"]
    assert "Traceback" not in out["message"] and "Error" not in out["message"]
    r = client.get("/api/v1/settings/models?mode=ollama&ollama_base_url=http://127.0.0.1:9")
    assert r.status_code == 502 and "Ollama" in r.get_json()["error"]["message"]


def test_connection_test_and_models_with_a_fake_provider(client, monkeypatch):
    class Fake:
        def list_models(self):
            return ["b-model", "m"]

        def close(self):
            pass

    monkeypatch.setattr(st, "build_client_for_arm", lambda *a, **k: Fake())
    body = {"mode": "omlx", "omlx": {"base_url": "http://127.0.0.1:8000/v1", "model": "m"}}
    assert client.post("/api/v1/settings/test", json=body).get_json()["ok"] is True
    body["omlx"]["model"] = "missing"
    out = client.post("/api/v1/settings/test", json=body).get_json()
    assert out["ok"] is False and "missing" in out["message"]
    assert client.get("/api/v1/settings/models?mode=omlx").get_json()["models"] == ["b-model", "m"]


def test_short_key_shows_no_prefix(client):
    assert _put(client, {"omlx": {"api_key": "short-k"}}).status_code == 200
    view = client.get("/api/v1/settings").get_json()["omlx"]
    assert view["key_set"] is True and view["key_prefix"] is None


@pytest.mark.parametrize("value,ok", [(300, True), (60, True), (900, True), (59, False), (901, False), ("abc", False),
                                      (120.5, False)])
def test_deadline_range(client, value, ok):
    r = _put(client, {"advanced": {"llm_deadline_s": value}})
    assert (r.status_code == 200) is ok
    if not ok:
        assert r.get_json()["error"]["key"] == "deadline_range"


def test_deadline_default_and_arm_timeout(client, arms):
    assert client.get("/api/v1/settings").get_json()["advanced"]["llm_deadline_s"] == 300
    s = st.default_settings("m")
    s["mode"] = "omlx"
    assert st.build_arm(s, arms)["timeout_s"] == 300.0


def test_formats_and_custom_endpoint_modes(client, arms):
    s = st.default_settings("m")
    s["mode"], s["omlx"]["format"] = "omlx", "anthropic"
    arm = st.build_arm(s, arms)
    assert arm["provider"] == "anthropic" and arm["place"] == "local_omlx" and arm["base_url"] == "http://127.0.0.1:8000/v1"
    s["mode"], s["ollama"]["model"], s["ollama"]["format"] = "ollama", "q", "anthropic"
    arm = st.build_arm(s, arms)
    assert arm["provider"] == "anthropic" and arm["base_url"] == "http://127.0.0.1:11434"
    s["mode"], s["custom"] = "custom", {"base_url": "http://localhost:9999/v1", "model": "c", "api_key": "", "format": "openai"}
    arm = st.build_arm(s, arms)
    assert arm["provider"] == "openai" and arm["place"] == "local_omlx" and st.is_cloud(s) is False
    s["custom"]["base_url"], s["custom"]["format"] = "https://api.example.com", "anthropic"
    arm = st.build_arm(s, arms)
    assert arm["provider"] == "anthropic" and arm["place"] == "custom_api" and st.is_cloud(s) is True


def test_custom_cloud_needs_https_and_the_acknowledgement(client):
    body = {"mode": "custom", "custom": {"base_url": "http://api.example.com/v1", "model": "c", "format": "anthropic"}}
    r = _put(client, body)
    assert r.status_code == 400 and r.get_json()["error"]["key"] == "custom_url_bad"
    body["custom"]["base_url"] = "https://api.example.com/v1"
    r = _put(client, body)
    assert r.status_code == 400 and r.get_json()["error"]["key"] == "ack_required_custom"
    r = _put(client, {**body, "acknowledge_cloud": True})
    assert r.status_code == 200 and r.get_json()["cloud"] is True and r.get_json()["custom"]["local"] is False
    # A loopback custom endpoint is local: no acknowledgement.
    r = _put(client, {"mode": "custom", "custom": {"base_url": "http://127.0.0.1:9000/v1", "model": "c"}})
    assert r.status_code == 200 and r.get_json()["cloud"] is False
    # oMLX stays loopback only.
    assert _put(client, {"mode": "omlx", "omlx": {"base_url": "https://api.example.com/v1", "model": "m"}}).status_code == 400


def test_custom_cloud_mode_runs_the_free_text_gate(make_app):
    client = make_app().test_client()
    body = {"mode": "custom", "custom": {"base_url": "https://api.example.com/v1", "model": "c"}, "acknowledge_cloud": True}
    assert _put(client, body).status_code == 200
    import io

    form = {"id": "R1", "name": "王大明", "sex": "男", "birthdate": "1970-01-01", "bp": "120/80", "hr": "70",
            "indication": "聯絡電話 0912-345-678", "cloud_consent": "1", "files": [(io.BytesIO(b"x"), "a.nii.gz")]}
    r = client.post("/api/v1/cases", data=form, content_type="multipart/form-data")
    assert r.status_code == 400 and r.get_json()["error"]["fields"]["indication"]["key"] == "free_text_identity"


def test_model_list_post_takes_a_draft_key_in_the_body(client, monkeypatch):
    seen = {}

    class Fake:
        def list_models(self):
            return ["z", "a"]

        def close(self):
            pass

    def fake_build(arm, providers, defaults, env=None, use_dotenv=True):
        seen["env"], seen["arm"] = env, arm
        return Fake()

    monkeypatch.setattr(st, "build_client_for_arm", fake_build)
    body = {"mode": "omlx", "omlx": {"model": "", "api_key": "draft-key-0123456789", "format": "anthropic"}}
    r = client.post("/api/v1/settings/models", json=body)
    assert r.status_code == 200 and r.get_json()["models"] == ["a", "z"]
    assert seen["env"] == {st.KEY_ENV: "draft-key-0123456789"} and seen["arm"]["provider"] == "anthropic"
    assert client.get("/api/v1/settings").get_json()["omlx"]["key_set"] is False  # nothing was saved


@pytest.mark.parametrize("value,ok", [(2048, True), (512, True), (8192, True), (511, False), (8193, False), ("abc", False),
                                      (1000.5, False)])
def test_max_tokens_range(client, value, ok):
    r = _put(client, {"advanced": {"llm_max_tokens": value}})
    assert (r.status_code == 200) is ok
    if not ok:
        assert r.get_json()["error"]["key"] == "tokens_range"


def test_max_tokens_default_and_saved_value(client):
    adv = client.get("/api/v1/settings").get_json()["advanced"]
    assert adv["llm_max_tokens"] == 2048 and adv["tokens_min"] == 512 and adv["tokens_max"] == 8192
    assert _put(client, {"advanced": {"llm_max_tokens": 4096}}).status_code == 200
    assert client.get("/api/v1/settings").get_json()["advanced"]["llm_max_tokens"] == 4096
