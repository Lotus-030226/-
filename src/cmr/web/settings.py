"""LLM settings of the web app: store, public view, arm builder, client factory, model list and connection test.

The settings file holds API keys. The file mode is 0600. No function returns a key; the public view
gives key_set and at most the first 4 characters of a long key.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Callable

from cmr.rag.clients import (
    CUSTOM_PLACE,
    LLMClientError,
    _validate_local_omlx_base_url,
    build_client_for_arm,
    register_log_secret,
    validate_custom_base_url,
)

MODES = ("gemini", "omlx", "ollama", "custom", "none")
FORMATS = ("openai", "anthropic")  # OpenAI chat completions, Anthropic messages (Claude format)
KEY_SECTIONS = ("gemini", "omlx", "custom")
DEFAULT_GEMINI_MODEL = "gemma-4-26b-a4b-it"
TEMPLATE_ARM = "D"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
KEY_ENV = "WEB_LLM_API_KEY"  # the key of the current mode goes to the client under this name (never from .env)
DEADLINE_DEFAULT, DEADLINE_MIN, DEADLINE_MAX = 300, 60, 900  # module 5 time limit of the web app, in seconds
TOKENS_DEFAULT, TOKENS_MIN, TOKENS_MAX = 2048, 512, 8192  # output cap of one module 5 reply, in tokens
CLOUD_WARNING = ("Gemini API 是 Google 的雲端服務。此模式會把去識別化的病例摘要送到 Google 以產生第四節；"
                 "檢查適應症與病史只在病例頁勾選同意且通過身分資訊掃描後才送出。")
CUSTOM_CLOUD_WARNING = ("自訂端點不在這台電腦上，是雲端服務。此模式會把去識別化的病例摘要送到該服務以產生第四節；"
                        "檢查適應症與病史只在病例頁勾選同意且通過身分資訊掃描後才送出。")
_MAX_TEXT = 300
_SECTION_FIELDS = {
    "gemini": ("model",),
    "omlx": ("base_url", "model", "format"),
    "ollama": ("base_url", "model", "format"),
    "custom": ("base_url", "model", "format"),
}


class SettingsError(ValueError):
    """Bad settings input. The message is safe to show to the user (no key, no stack trace).

    key and params let the page show the message in its own language (i18n key "srv.<key>").
    """

    def __init__(self, message: str, key: str = "bad_format", **params: Any) -> None:
        super().__init__(message)
        self.key = key
        self.params = params


def default_settings(template_model: str | None = None) -> dict[str, Any]:
    """Returns the default settings. Local services use the loopback address."""
    host = "127.0.0.1"
    return {
        "mode": "none",
        "gemini": {"model": DEFAULT_GEMINI_MODEL, "api_key": ""},
        "omlx": {"base_url": f"http://{host}:8000/v1", "model": template_model or "", "api_key": "", "format": "openai"},
        "ollama": {"base_url": f"http://{host}:11434", "model": "", "format": "openai"},
        "custom": {"base_url": "", "model": "", "api_key": "", "format": "openai"},
        "advanced": {"llm_deadline_s": DEADLINE_DEFAULT, "llm_max_tokens": TOKENS_DEFAULT},
    }


def key_prefix(key: str) -> str | None:
    """Returns the first 4 characters of a long key (the page shows them before a mask), else None."""
    return key[:4] if len(key) >= 12 else None


def custom_is_local(settings: dict[str, Any]) -> bool | None:
    """True for a loopback custom endpoint, False for a cloud one, None for an empty or bad URL."""
    url = (settings.get("custom") or {}).get("base_url") or ""
    if not url:
        return None
    try:
        return validate_custom_base_url(url)
    except ValueError:
        return None


def is_cloud(settings: dict[str, Any]) -> bool:
    """True when the current mode sends data off this computer (Gemini, or a non-loopback custom endpoint)."""
    mode = settings.get("mode")
    if mode == "gemini":
        return True
    if mode == "custom":
        return custom_is_local(settings) is not True  # a bad URL counts as cloud (the safe side)
    return False


def deadline_of(settings: dict[str, Any]) -> int:
    return int((settings.get("advanced") or {}).get("llm_deadline_s") or DEADLINE_DEFAULT)


def max_tokens_of(settings: dict[str, Any]) -> int:
    return int((settings.get("advanced") or {}).get("llm_max_tokens") or TOKENS_DEFAULT)


def public_view(settings: dict[str, Any]) -> dict[str, Any]:
    """Returns the settings without any key. A key becomes key_set and key_prefix (first 4 characters, long keys only)."""
    out: dict[str, Any] = {"mode": settings["mode"]}
    for name in ("gemini", "omlx", "ollama", "custom"):
        sec = {k: v for k, v in settings[name].items() if k != "api_key"}
        if name in KEY_SECTIONS:
            key = settings[name].get("api_key") or ""
            sec["key_set"] = bool(key)
            sec["key_prefix"] = key_prefix(key)
        out[name] = sec
    out["custom"]["local"] = custom_is_local(settings)
    out["advanced"] = {"llm_deadline_s": deadline_of(settings), "min": DEADLINE_MIN, "max": DEADLINE_MAX,
                       "llm_max_tokens": max_tokens_of(settings), "tokens_min": TOKENS_MIN, "tokens_max": TOKENS_MAX}
    out["cloud"] = is_cloud(settings)
    out["cloud_warning"] = CLOUD_WARNING
    return out


def _clean_text(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise SettingsError(f"{label} 必須是文字", "bad_format", label=label)
    value = value.strip()
    if len(value) > _MAX_TEXT or any(ord(c) < 32 for c in value):
        raise SettingsError(f"{label} 格式不正確", "bad_format", label=label)
    return value


def _is_mask(value: str) -> bool:
    """True when the page sent back the masked display of a stored key (it holds the ellipsis or a star)."""
    return "…" in value or "*" in value or "•" in value


def check_local_url(url: str, label: str) -> None:
    """Raises SettingsError when the URL is not a local (loopback) http URL."""
    try:
        _validate_local_omlx_base_url(url)
    except ValueError:
        raise SettingsError(f"{label} 只能指向本機（127.0.0.1、localhost）", "url_not_local", label=label) from None


def check_custom_url(url: str) -> bool:
    """Returns True for a loopback custom URL. Raises SettingsError for a bad URL or a cloud URL without https."""
    try:
        return validate_custom_base_url(url)
    except ValueError:
        raise SettingsError("自訂端點網址需為 http(s)；非本機位址必須使用 https", "custom_url_bad") from None


def _tokens(value: Any) -> int:
    try:
        val = int(value)
        if isinstance(value, bool) or float(value) != val:
            raise ValueError
    except (TypeError, ValueError):
        raise SettingsError("回覆長度上限需為整數", "tokens_range", min=TOKENS_MIN, max=TOKENS_MAX) from None
    if not TOKENS_MIN <= val <= TOKENS_MAX:
        raise SettingsError(f"回覆長度上限需介於 {TOKENS_MIN} 與 {TOKENS_MAX}", "tokens_range", min=TOKENS_MIN, max=TOKENS_MAX)
    return val


def _deadline(value: Any) -> int:
    try:
        val = int(value)
        if isinstance(value, bool) or float(value) != val:
            raise ValueError
    except (TypeError, ValueError):
        raise SettingsError("時間上限需為整數秒", "deadline_range", min=DEADLINE_MIN, max=DEADLINE_MAX) from None
    if not DEADLINE_MIN <= val <= DEADLINE_MAX:
        raise SettingsError(f"時間上限需介於 {DEADLINE_MIN} 與 {DEADLINE_MAX} 秒", "deadline_range",
                            min=DEADLINE_MIN, max=DEADLINE_MAX)
    return val


def merge_update(current: dict[str, Any], body: dict[str, Any], *, require_ack: bool = True,
                 require_model: bool = True) -> dict[str, Any]:
    """Returns new settings from a PUT body.

    Keys: a missing or null api_key keeps the stored key.
    The masked display of the stored key also keeps it.
    An empty api_key or clear_key=true removes it.
    require_ack=False is for the connection test and the model list of a draft.
    In that case, nothing is saved and no case data is sent.
    require_model=False is for the model list only.
    """
    if not isinstance(body, dict):
        raise SettingsError("設定格式不正確", "bad_format", label="settings")
    new = copy.deepcopy(current)
    if "mode" in body:
        if body["mode"] not in MODES:
            raise SettingsError("模式只能是 gemini、omlx、ollama、custom 或 none", "bad_mode")
        new["mode"] = body["mode"]
    for name, fields in _SECTION_FIELDS.items():
        sec = body.get(name)
        if sec is None:
            continue
        if not isinstance(sec, dict):
            raise SettingsError(f"{name} 設定格式不正確", "bad_format", label=name)
        for field in fields:
            if field in sec and sec[field] is not None:
                new[name][field] = _clean_text(sec[field], f"{name}.{field}")
        if name in KEY_SECTIONS:
            raw = sec.get("api_key")
            if sec.get("clear_key") or raw == "":
                new[name]["api_key"] = ""
            elif isinstance(raw, str) and raw.strip() and not _is_mask(raw):
                new[name]["api_key"] = _clean_text(raw, f"{name} API key")
            elif raw is not None and not isinstance(raw, str):
                raise SettingsError(f"{name} API key 必須是文字", "bad_format", label=f"{name} API key")
    for name in ("omlx", "ollama", "custom"):
        if new[name].get("format", "openai") not in FORMATS:
            raise SettingsError("API 格式只能是 openai 或 anthropic", "bad_format", label=f"{name}.format")
    adv = body.get("advanced")
    if adv is not None:
        if not isinstance(adv, dict):
            raise SettingsError("advanced 設定格式不正確", "bad_format", label="advanced")
        if adv.get("llm_deadline_s") is not None:
            new["advanced"]["llm_deadline_s"] = _deadline(adv["llm_deadline_s"])
        if adv.get("llm_max_tokens") is not None:
            new["advanced"]["llm_max_tokens"] = _tokens(adv["llm_max_tokens"])
    check_local_url(new["omlx"]["base_url"], "oMLX 網址")
    check_local_url(new["ollama"]["base_url"].rstrip("/") + "/v1", "Ollama 網址")
    if new["custom"]["base_url"]:
        check_custom_url(new["custom"]["base_url"])
    elif new["mode"] == "custom":
        raise SettingsError("請填寫自訂端點網址", "custom_url_required")
    if require_ack and not body.get("acknowledge_cloud"):
        gem_key_changed = new["gemini"]["api_key"] and new["gemini"]["api_key"] != current["gemini"].get("api_key")
        if gem_key_changed or (new["mode"] == "gemini" and current["mode"] != "gemini"):
            raise SettingsError("使用 Gemini API 前，請先確認：" + CLOUD_WARNING, "ack_required")
        target_changed = (current["mode"] != "custom" or not is_cloud(current)
                          or new["custom"]["base_url"] != current["custom"]["base_url"])
        if new["mode"] == "custom" and is_cloud(new) and target_changed:
            raise SettingsError("使用雲端的自訂端點前，請先確認：" + CUSTOM_CLOUD_WARNING, "ack_required_custom")
    if new["mode"] == "gemini" and not new["gemini"]["api_key"]:
        raise SettingsError("Gemini 模式需要 API key", "gemini_key_required")
    if require_model and new["mode"] != "none" and not new[new["mode"]]["model"]:
        raise SettingsError("請填寫模型名稱", "model_required")
    return new


class SettingsStore:
    """Load and save the settings JSON file (mode 0600). Thread safe."""

    def __init__(self, path: Path | str, template_model: str | None = None) -> None:
        self.path = Path(path)
        self._template_model = template_model
        self._lock = threading.Lock()

    def load(self) -> dict[str, Any]:
        data = default_settings(self._template_model)
        if self.path.is_file():
            try:
                stored = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                stored = {}
            if isinstance(stored, dict):
                if stored.get("mode") in MODES:
                    data["mode"] = stored["mode"]
                for name in ("gemini", "omlx", "ollama", "custom"):
                    if isinstance(stored.get(name), dict):
                        data[name].update({k: v for k, v in stored[name].items() if k in data[name] and isinstance(v, str)})
                    if data[name].get("format", "openai") not in FORMATS:
                        data[name]["format"] = "openai"
                adv = stored.get("advanced")
                if isinstance(adv, dict):
                    try:
                        data["advanced"]["llm_deadline_s"] = _deadline(adv.get("llm_deadline_s"))
                    except SettingsError:
                        pass  # a bad stored value falls back to the default
                    try:
                        data["advanced"]["llm_max_tokens"] = _tokens(adv.get("llm_max_tokens", TOKENS_DEFAULT))
                    except SettingsError:
                        pass
        for name in KEY_SECTIONS:
            register_log_secret(data[name].get("api_key") or None)
        return data

    def save(self, settings: dict[str, Any]) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".settings-", suffix=".json")
            try:
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(settings, f, ensure_ascii=False, indent=2)
                os.replace(tmp, self.path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
            os.chmod(self.path, 0o600)
        for name in KEY_SECTIONS:
            register_log_secret(settings[name].get("api_key") or None)

    def update(self, body: dict[str, Any]) -> dict[str, Any]:
        new = merge_update(self.load(), body)
        self.save(new)
        return new


# ---------------------------------------------------------------------------
# Arms and clients
# ---------------------------------------------------------------------------


def arm_name_for(settings: dict[str, Any]) -> str:
    mode = settings["mode"]
    return "none" if mode == "none" else f"web-{mode}"


def build_arm(settings: dict[str, Any], arms: dict[str, Any]) -> dict[str, Any] | None:
    """Returns an arm dict made from the arm D template, or None for mode none.

    The function never edits the arms file.

    Provider and place by mode and API format:
      gemini                       gemini / gemini_api
      omlx, ollama (OpenAI)        omlx / local_omlx (Ollama uses its /v1 route)
      omlx, ollama (Claude)        anthropic / local_omlx (POST /v1/messages)
      custom on a loopback URL     openai or anthropic / local_omlx
      custom on a cloud URL        openai or anthropic / custom_api
    """
    mode = settings["mode"]
    if mode == "none":
        return None
    base = dict((arms.get("arms") or {}).get(TEMPLATE_ARM) or {})
    for key in ("source_repo", "revision", "subfolder", "base_url", "input_cost_per_1m_usd", "output_cost_per_1m_usd"):
        base.pop(key, None)
    base["rag"] = True
    base["timeout_s"] = float(deadline_of(settings))
    if mode == "gemini":
        base.update(provider="gemini", place="gemini_api", model=settings["gemini"]["model"],
                    description="Web app setting: Gemini API with RAG.")
    elif mode == "omlx":
        claude = settings["omlx"].get("format") == "anthropic"
        base.update(provider="anthropic" if claude else "omlx", place="local_omlx", model=settings["omlx"]["model"],
                    base_url=settings["omlx"]["base_url"].rstrip("/"),
                    description="Web app setting: local oMLX with RAG" + (" (Claude format)." if claude else "."))
    elif mode == "ollama":
        root = settings["ollama"]["base_url"].rstrip("/")
        if settings["ollama"].get("format") == "anthropic":
            base.update(provider="anthropic", place="local_omlx", model=settings["ollama"]["model"], base_url=root,
                        description="Web app setting: local Ollama (Claude format, /v1/messages) with RAG.")
        else:
            base.update(provider="omlx", place="local_omlx", model=settings["ollama"]["model"], base_url=root + "/v1",
                        description="Web app setting: local Ollama (OpenAI-compatible route) with RAG.")
    else:
        local = custom_is_local(settings) is True
        provider = "anthropic" if settings["custom"].get("format") == "anthropic" else "openai"
        base.update(provider=provider, place="local_omlx" if local else CUSTOM_PLACE, model=settings["custom"]["model"],
                    base_url=settings["custom"]["base_url"].rstrip("/"),
                    description="Web app setting: custom endpoint with RAG.")
    return base


def _key_of(settings: dict[str, Any]) -> str:
    mode = settings["mode"]
    return (settings.get(mode) or {}).get("api_key") or "" if mode in KEY_SECTIONS else ""


def _env_for(settings: dict[str, Any]) -> dict[str, str]:
    key = _key_of(settings)
    return {KEY_ENV: key} if key else {}


def _providers(arms: dict[str, Any]) -> dict[str, Any]:
    """Returns the providers config with one key name for every provider (the key of the current mode)."""
    providers = copy.deepcopy(arms.get("providers") or {})
    providers.setdefault("gemini", {"base_url": GEMINI_BASE_URL})
    for name in ("gemini", "omlx", "openai", "anthropic"):
        providers.setdefault(name, {})
        providers[name]["api_key_env"] = KEY_ENV
    return providers


def make_client_factory(settings: dict[str, Any]) -> Callable[..., Any]:
    """Returns a client factory for module 5. The key comes from the settings, never from .env."""
    env = _env_for(settings)

    def factory(arm_run: dict[str, Any], providers: dict[str, Any], defaults: dict[str, Any]) -> Any:
        return build_client_for_arm(arm_run, _providers({"providers": providers}), defaults, env=env, use_dotenv=False)

    return factory


def _client_for_listing(settings: dict[str, Any], arms: dict[str, Any], timeout_s: float) -> Any:
    arm = build_arm(settings, arms)
    if arm is None:
        raise SettingsError("目前模式為「不使用 AI」，沒有可測試的服務", "mode_none_test")
    arm = {**arm, "timeout_s": timeout_s, "max_retries": 0}
    return build_client_for_arm(arm, _providers(arms), arms.get("defaults") or {}, env=_env_for(settings), use_dotenv=False)


_NAMES = {"gemini": "Gemini API", "omlx": "oMLX", "ollama": "Ollama", "custom": "自訂端點"}


def list_models(settings: dict[str, Any], arms: dict[str, Any], timeout_s: float = 8.0) -> list[str]:
    """Returns the model ids of the provider of the current mode. Raises SettingsError with a safe message."""
    mode = settings["mode"]
    if mode == "gemini" and not settings["gemini"].get("api_key"):
        raise SettingsError("尚未設定 Gemini API key", "gemini_key_required")
    try:
        client = _client_for_listing(settings, arms, timeout_s)
    except SettingsError:
        raise
    except ValueError:
        if mode == "custom":
            raise SettingsError("自訂端點網址需為 http(s)；非本機位址必須使用 https", "custom_url_bad") from None
        raise SettingsError(f"{_NAMES.get(mode, mode)} 網址不允許（只能指向本機）", "url_not_local", label=_NAMES.get(mode, mode)) from None
    try:
        return sorted(client.list_models())
    except LLMClientError as exc:
        msg, key, params = _friendly_error(mode, settings, str(exc))
        raise SettingsError(msg, key, **params) from None
    except Exception:  # noqa: BLE001 - never show a stack trace or a raw message
        raise SettingsError(f"無法連線到 {_NAMES.get(mode, mode)}", "unreachable", name=_NAMES.get(mode, mode), where="") from None
    finally:
        if hasattr(client, "close"):
            client.close()


def _friendly_error(mode: str, settings: dict[str, Any], raw: str) -> tuple[Any, ...]:
    """Returns (message, key, params) for SettingsError. The message never holds a raw error text."""
    name = _NAMES.get(mode, mode)
    url = "" if mode == "gemini" else settings[mode]["base_url"]
    where = f"（{url}）" if url else ""
    p = {"name": name, "where": url}
    if "HTTP 401" in raw or "HTTP 403" in raw:
        return f"{name} 拒絕存取：API key 不正確或沒有權限", "denied", p
    if "HTTP 404" in raw:
        return f"{name}{where} 找不到模型清單路徑，請確認網址", "not_found_path", p
    if "HTTP" in raw:
        return f"{name}{where} 回應錯誤", "http_error", p
    if "Timeout" in raw:
        return f"連線到 {name}{where} 逾時，請確認服務已啟動", "timeout", p
    return f"無法連線到 {name}{where}，請確認服務已啟動", "unreachable", p


def check_connection(settings: dict[str, Any], arms: dict[str, Any]) -> dict[str, Any]:
    """Makes one small request (the model list) and checks that the chosen model exists. Sends no case data."""
    mode = settings["mode"]
    if mode == "none":
        return {"ok": True, "message": "不使用 AI：不需要連線。", "key": "none_ok", "params": {}}
    try:
        models = list_models(settings, arms)
    except SettingsError as exc:
        return {"ok": False, "message": str(exc), "key": exc.key, "params": exc.params}
    model = settings[mode]["model"]
    found = model in models or f"models/{model}" in models
    if not found:
        return {"ok": False, "message": f"已連線（{len(models)} 個模型），但找不到模型「{model}」",
                "models_count": len(models), "key": "model_missing", "params": {"n": len(models), "model": model}}
    return {"ok": True, "message": f"連線成功，找到模型「{model}」", "models_count": len(models),
            "key": "connected", "params": {"model": model}}
