"""Provides LLM HTTP clients with retries, rate limits and secret redaction.

Formats:
- OpenAI chat completions (local oMLX, Ollama or a custom endpoint)
- Anthropic messages (Claude format, local or custom endpoint)
- the Gemini REST API
Every client accepts only a sealed DeidentifiedPrompt.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import time
import traceback
from urllib.parse import quote, quote_plus, urlsplit
from typing import TYPE_CHECKING, Any, Callable, Protocol, Sequence

from dotenv import dotenv_values

from cmr.paths import PROJECT_ROOT
from cmr.rag.prompt import DeidentifiedPrompt, is_valid_deidentified_prompt, scan_prompt_text

if TYPE_CHECKING:
    import httpx

logger = logging.getLogger("cmr.rag")

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
RAG_ENV_KEYS = ("GEMINI_API_KEY", "OMLX_API_KEY", "OMLX_BASE_URL", "CMR_RAG_SALT")
ANTHROPIC_VERSION = "2023-06-01"
# Places: local_omlx (loopback only), gemini_api (Gemini cloud), custom_api (a cloud endpoint that the user sets, https only).
CUSTOM_PLACE = "custom_api"
_GEMINI_MODEL_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_LOCAL_OMLX_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})

_HEADER_SECRET_PATTERNS = (
    (re.compile(r"(Bearer\s+)[^\s\"',;]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(Basic\s+)[A-Za-z0-9+/=._-]+", re.IGNORECASE), r"\1[REDACTED]"),
    (
        re.compile(
            r"(Authorization['\"]?\s*[:=]\s*['\"]?(?:(?:Bearer|Basic|Token)\s+)?)[^\s\"',;]+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
    (re.compile(r"(x-(?:goog-)?api-key['\"]?\s*[:=]\s*['\"]?)[^\s\"',;]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(https?://)([^/\s@\"']+)@", re.IGNORECASE), r"\1[REDACTED]@"),
    (
        re.compile(
            r"([?&;](?:api[_-]?key|apikey|key|token|access[_-]?token|auth[_-]?token|secret)=)[^&\s\"'#]+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
)


def _require_httpx() -> Any:
    """Imports httpx on demand so modules load without the rag extra."""
    try:
        import httpx as httpx_mod
    except ImportError as exc:
        raise ImportError(
            "httpx is required for RAG LLM clients; install with 'uv sync --extra rag'."
        ) from exc
    return httpx_mod


def _redact_arg(value: Any, secrets: Sequence[str]) -> Any:
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, str):
        return redact_secrets(value, secrets)
    return redact_secrets(str(value), secrets)


class SecretRedactingFilter(logging.Filter):
    """Strips registered secrets from log messages, args and tracebacks."""

    def __init__(self, secrets: Sequence[str] = ()) -> None:
        super().__init__()
        self._secrets: set[str] = {s for s in secrets if s and len(s) >= 4}

    def register_secret(self, secret: str | None) -> None:
        if secret and len(secret) >= 4:
            self._secrets.add(secret)

    def get_secrets(self) -> tuple[str, ...]:
        return tuple(self._secrets)

    def filter(self, record: logging.LogRecord) -> bool:
        secrets = self.get_secrets()
        # Formats the final message first. Then masks it and clears the args.
        # This catches a secret that is split between msg and args.
        # It also keeps numeric %-formatting (for example %.2f) correct.
        try:
            formatted = record.getMessage()
        except Exception:  # noqa: BLE001 - a bad format must not stop the log
            parts = [str(record.msg)]
            if record.args:
                args = record.args if isinstance(record.args, tuple) else (record.args,)
                parts.extend(str(_redact_arg(a, secrets)) for a in args)
            formatted = " ".join(parts)
        record.msg = redact_secrets(formatted, secrets)
        record.args = None

        if record.exc_info:
            if isinstance(record.exc_info, tuple) and len(record.exc_info) == 3 and record.exc_info[1] is not None:
                formatted = "".join(traceback.format_exception(*record.exc_info)).rstrip("\n")
                record.exc_text = redact_secrets(formatted, secrets)
            record.exc_info = None

        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text, secrets)
        if record.stack_info:
            record.stack_info = redact_secrets(str(record.stack_info), secrets)
        return True


_REDACT_FILTER = SecretRedactingFilter()
_REGISTERED_SALTS: set[str] = set()


def _configure_rag_loggers() -> None:
    """Attaches the secret redaction filter to cmr.rag, httpx, and httpcore loggers."""
    for name in ("cmr.rag", "httpx", "httpcore"):
        target = logging.getLogger(name)
        if _REDACT_FILTER not in target.filters:
            target.addFilter(_REDACT_FILTER)
    for noisy_name in ("httpx", "httpcore"):
        noisy = logging.getLogger(noisy_name)
        noisy.setLevel(logging.WARNING)


_configure_rag_loggers()


def register_log_secret(secret: str | None) -> None:
    """Registers a secret string so RAG and HTTP logs always redact it."""
    _REDACT_FILTER.register_secret(secret)


def register_salt_secret(salt: str | None) -> None:
    """Registers a de-identification salt for both log redaction and pre-send prompt scanning."""
    if salt and len(salt) >= 4:
        _REGISTERED_SALTS.add(salt)
        _REDACT_FILTER.register_secret(salt)


def get_registered_salts() -> tuple[str, ...]:
    """Returns all registered de-identification salts plus runtime CMR_RAG_SALT."""
    salts = set(_REGISTERED_SALTS)
    env_salt = os.environ.get("CMR_RAG_SALT", "").strip()
    if len(env_salt) >= 4:
        salts.add(env_salt)
    return tuple(sorted(salts))


def get_registered_secrets() -> tuple[str, ...]:
    """Returns all secret values registered for redaction."""
    return _REDACT_FILTER.get_secrets()


def _secret_variants(secret: str) -> set[str]:
    """Returns the plain and URL-encoded forms of a secret."""
    return {secret, quote(secret, safe=""), quote_plus(secret, safe="")}


def redact_secrets(text: str, secrets: Sequence[str] = ()) -> str:
    """Removes known secret values, auth headers, URL userinfo, and key query params from text."""
    redacted = str(text)
    combined = set(secrets) | set(_REDACT_FILTER.get_secrets())
    variants: set[str] = set()
    for secret in combined:
        if secret and len(secret) >= 4:
            variants |= _secret_variants(secret)
    for secret in sorted(variants, key=len, reverse=True):
        redacted = redacted.replace(secret, "[REDACTED]")
    for pattern, repl in _HEADER_SECRET_PATTERNS:
        redacted = pattern.sub(repl, redacted)
    return redacted


def mask_registered_secrets(
    text: str,
    secrets: Sequence[str] = (),
    *,
    min_len: int = 8,
) -> tuple[str, bool]:
    """Masks only registered secret values of at least min_len chars without header/URL regexes."""
    original = str(text)
    combined = set(secrets) | set(_REDACT_FILTER.get_secrets())
    variants: set[str] = set()
    for secret in combined:
        if secret and len(secret) >= min_len:
            variants |= _secret_variants(secret)
    masked = original
    for secret in sorted(variants, key=len, reverse=True):
        if secret in masked:
            masked = masked.replace(secret, "[REDACTED]")
    return masked, masked != original


def _validate_local_omlx_base_url(base_url: str) -> None:
    """Accepts only loopback http(s) URLs (127.0.0.1, ::1, localhost) for local_omlx arms."""
    safe_url = redact_secrets(base_url)
    raw = str(base_url).strip()
    try:
        parsed = urlsplit(raw)
        host = (parsed.hostname or "").lower()
        _ = parsed.port
    except ValueError:
        raise ValueError(
            f"place 'local_omlx' requires a valid loopback base_url "
            f"(127.0.0.1, ::1, or localhost); got {safe_url!r}"
        ) from None
    if parsed.scheme.lower() not in ("http", "https") or host not in _LOCAL_OMLX_LOOPBACK_HOSTS:
        raise ValueError(
            f"place 'local_omlx' requires a loopback base_url "
            f"(127.0.0.1, ::1, or localhost); got {safe_url!r}"
        )


class LLMClientError(RuntimeError):
    """Signals a client error without API keys or request headers."""


@dataclass(frozen=True)
class LLMResponse:
    """Holds a normalized generation response across cloud and local providers."""

    text: str
    model: str
    provider: str
    latency_s: float
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    finish_reason: str | None
    status_code: int


class LLMClient(Protocol):
    """Defines the unified interface for RAG experiment LLM providers."""

    provider: str

    def generate(
        self,
        prompt: DeidentifiedPrompt,
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Generates one completion for a sealed DeidentifiedPrompt."""
        ...

    def list_models(self) -> list[str]:
        """Returns available model identifiers from the provider endpoint."""
        ...


class RateLimiter:
    """Limits the request rate with a minimum interval. The clock and sleeper are injectable for tests."""

    def __init__(
        self,
        min_interval_s: float = 0.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval_s = max(0.0, float(min_interval_s))
        self._clock = clock
        self._sleeper = sleeper
        self._last_call: float | None = None

    def wait(self) -> float:
        """Sleeps if needed to respect min_interval_s and return the slept duration."""
        now = self._clock()
        slept = 0.0
        if self.min_interval_s > 0.0 and self._last_call is not None:
            elapsed = now - self._last_call
            remaining = self.min_interval_s - elapsed
            if remaining > 0.0:
                self._sleeper(remaining)
                slept = remaining
                now = self._clock()
        self._last_call = now
        return slept


_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def provider_secret_env_names(providers_cfg: dict[str, Any] | None) -> tuple[str, ...]:
    """Returns the api_key_env names that the providers config defines."""
    names: list[str] = []
    for pcfg in (providers_cfg or {}).values():
        if isinstance(pcfg, dict) and pcfg.get("api_key_env"):
            name = str(pcfg["api_key_env"]).strip()
            if _ENV_NAME_RE.fullmatch(name):
                names.append(name)
    return tuple(names)


def load_rag_env(
    env_file: Path | str | None = None,
    *,
    use_dotenv: bool = True,
    extra_secret_keys: Sequence[str] = (),
) -> dict[str, str]:
    """Loads RAG environment variables from .env (at runtime) and os.environ without logging them.

    extra_secret_keys holds custom api_key_env names from the arms config.
    The function registers each loaded key value for log masking.
    """
    secret_keys = ["GEMINI_API_KEY", "OMLX_API_KEY"]
    for name in extra_secret_keys:
        name = str(name).strip()
        if _ENV_NAME_RE.fullmatch(name) and name not in secret_keys:
            secret_keys.append(name)
    wanted_keys = set(RAG_ENV_KEYS) | set(secret_keys)
    values: dict[str, str] = {}
    dotenv_disabled = os.environ.get("CMR_RAG_NO_DOTENV", "").strip().lower() in ("1", "true", "yes")
    if use_dotenv and not dotenv_disabled:
        path = Path(env_file) if env_file is not None else (PROJECT_ROOT / ".env")
        if path.is_file():
            for key, val in dotenv_values(path).items():
                if key in wanted_keys and val:
                    values[key] = str(val)
    for key in sorted(wanted_keys):
        env_val = os.environ.get(key)
        if env_val:
            values[key] = env_val
    for key in secret_keys:
        if values.get(key):
            register_log_secret(values[key])
    if values.get("CMR_RAG_SALT"):
        register_salt_secret(values["CMR_RAG_SALT"])
    return values


def _parse_retry_after(headers: Any) -> float | None:
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        val = float(raw.strip())
    except ValueError:
        return None
    return max(0.0, val)


class _BaseHTTPClient:
    """Provides shared HTTP request logic: retries, rate limiting and secret redaction."""

    provider: str = "http"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        max_retries: int = 3,
        backoff_base_s: float = 1.0,
        min_interval_s: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        http_client: httpx.Client | None = None,
        trust_env: bool = True,
    ) -> None:
        httpx_mod = _require_httpx()
        _configure_rag_loggers()
        self.base_url = base_url.rstrip("/")
        self._api_key = (api_key or "").strip()
        if self._api_key:
            register_log_secret(self._api_key)
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_s = max(0.0, float(backoff_base_s))
        self._clock = clock
        self._sleeper = sleeper
        self._limiter = RateLimiter(min_interval_s=min_interval_s, clock=clock, sleeper=sleeper)
        self._owns_client = http_client is None
        self._client = http_client or httpx_mod.Client(timeout=self.timeout_s, trust_env=bool(trust_env))

    def close(self) -> None:
        """Closes the underlying httpx client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> _BaseHTTPClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _secrets(self) -> tuple[str, ...]:
        registered = get_registered_secrets()
        if self._api_key and self._api_key not in registered:
            return (*registered, self._api_key)
        return registered

    def _validate_prompt_before_send(self, prompt: Any) -> DeidentifiedPrompt:
        """Enforces DeidentifiedPrompt input and scans the final prompt text before any send."""
        if not is_valid_deidentified_prompt(prompt):
            raise ValueError(
                f"{self.provider} client accepts only a DeidentifiedPrompt created by build_messages; "
                f"got {type(prompt).__name__}"
            )
        counts = scan_prompt_text(
            prompt.system_prompt,
            prompt.user_prompt,
            salts=get_registered_salts(),
            secrets=self._secrets(),
        )
        total_matches = sum(counts.values())
        if total_matches > 0:
            logger.error(
                "Pre-send de-identification scan blocked %s request: matches=%d",
                self.provider,
                total_matches,
            )
            raise ValueError(
                f"Pre-send de-identification scan blocked {self.provider} request: "
                f"{total_matches} forbidden match(es) detected ([REDACTED])"
            )
        logger.info(
            "Pre-send de-identification scan passed for %s request: matches=%d",
            self.provider,
            0,
        )
        return prompt

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        json_body: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], int, float]:
        httpx_mod = _require_httpx()
        last_error: str = "Unknown HTTP error"
        secrets = self._secrets()
        for attempt in range(self.max_retries + 1):
            self._limiter.wait()
            t0 = self._clock()
            try:
                resp = self._client.request(
                    method,
                    url,
                    headers=headers,
                    json=json_body,
                    timeout=self.timeout_s,
                )
            except (httpx_mod.TimeoutException, httpx_mod.TransportError) as exc:
                last_error = redact_secrets(f"{type(exc).__name__}: {exc}", secrets)
                logger.warning(
                    "Provider %s request error on attempt %d/%d: %s",
                    self.provider,
                    attempt + 1,
                    self.max_retries + 1,
                    last_error,
                )
                if attempt < self.max_retries:
                    delay = self.backoff_base_s * (2**attempt)
                    self._sleeper(delay)
                    continue
                raise LLMClientError(f"{self.provider} request failed: {last_error}") from None
            except Exception as exc:  # noqa: BLE001
                # Catches every other error (HTTPError, InvalidURL, CookieConflict, StreamError, header encoding errors).
                # The text can hold a secret, so the code masks it and drops the original exception chain.
                masked = redact_secrets(f"{type(exc).__name__}: {exc}", secrets)
                raise LLMClientError(f"{self.provider} request failed: {masked}") from None

            latency_s = max(0.0, float(self._clock() - t0))
            status = int(resp.status_code)
            if status in RETRYABLE_STATUS_CODES:
                body_snippet = redact_secrets(resp.text[:300], secrets)
                last_error = f"HTTP {status}: {body_snippet}"
                logger.warning(
                    "Provider %s received retryable HTTP %d on attempt %d/%d",
                    self.provider,
                    status,
                    attempt + 1,
                    self.max_retries + 1,
                )
                if attempt < self.max_retries:
                    retry_after = _parse_retry_after(resp.headers)
                    delay = retry_after if retry_after is not None else self.backoff_base_s * (2**attempt)
                    self._sleeper(delay)
                    continue
                raise LLMClientError(f"{self.provider} failed after retries: {last_error}")

            if status >= 400:
                body_snippet = redact_secrets(resp.text[:300], secrets)
                raise LLMClientError(f"{self.provider} HTTP {status}: {body_snippet}")

            try:
                payload = resp.json()
            except Exception as exc:  # noqa: BLE001 - also covers httpx stream errors
                raise LLMClientError(
                    redact_secrets(f"{self.provider} returned invalid JSON: {exc}", secrets)
                ) from None
            return payload, status, latency_s

        raise LLMClientError(f"{self.provider} request failed: {last_error}")


class OpenAICompatClient(_BaseHTTPClient):
    """Calls the OpenAI-compatible chat completions API of a local oMLX server."""

    provider = "omlx"

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str | None = None,
        timeout_s: float = 120.0,
        max_retries: int = 3,
        backoff_base_s: float = 1.0,
        min_interval_s: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        http_client: httpx.Client | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        trust_env: bool = False,
    ) -> None:
        self.chat_template_kwargs = dict(chat_template_kwargs) if chat_template_kwargs else None
        # trust_env=False keeps a shell HTTP_PROXY from routing local oMLX traffic (prompt and key) off the machine.
        super().__init__(
            base_url=base_url,
            api_key=api_key,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            min_interval_s=min_interval_s,
            clock=clock,
            sleeper=sleeper,
            http_client=http_client,
            trust_env=trust_env,
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def generate(
        self,
        prompt: DeidentifiedPrompt,
        *extra_args: Any,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        if extra_args:
            raise ValueError(
                f"{self.provider} client accepts only a single DeidentifiedPrompt created by build_messages"
            )
        checked = self._validate_prompt_before_send(prompt)
        url = f"{self.base_url}/chat/completions"
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": checked.system_prompt},
                {"role": "user", "content": checked.user_prompt},
            ],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if self.chat_template_kwargs:
            body["chat_template_kwargs"] = dict(self.chat_template_kwargs)
        payload, status, latency_s = self._request_json("POST", url, headers=self._headers(), json_body=body)
        choices = payload.get("choices") or []
        if not choices:
            raise LLMClientError(f"{self.provider} response contained no choices")
        first = choices[0] or {}
        message = first.get("message") or {}
        text = str(message.get("content") or "")
        finish_reason = first.get("finish_reason")
        usage = payload.get("usage") or {}
        in_tok = usage.get("prompt_tokens")
        out_tok = usage.get("completion_tokens")
        tot_tok = usage.get("total_tokens")
        return LLMResponse(
            text=text,
            model=str(payload.get("model") or model),
            provider=self.provider,
            latency_s=latency_s,
            input_tokens=int(in_tok) if in_tok is not None else None,
            output_tokens=int(out_tok) if out_tok is not None else None,
            total_tokens=int(tot_tok) if tot_tok is not None else None,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            status_code=status,
        )

    def list_models(self) -> list[str]:
        url = f"{self.base_url}/models"
        payload, _, _ = self._request_json("GET", url, headers=self._headers())
        data = payload.get("data") or []
        return [str(item["id"]) for item in data if isinstance(item, dict) and item.get("id")]


class OpenAIFormatClient(OpenAICompatClient):
    """Calls the OpenAI chat completions API of a custom endpoint (POST /v1/chat/completions, Bearer key).

    It sends no chat_template_kwargs, because a strict server refuses unknown fields.
    """

    provider = "openai"

    def __init__(self, *, base_url: str, trust_env: bool = False, **kwargs: Any) -> None:
        kwargs.pop("chat_template_kwargs", None)
        super().__init__(base_url=base_url, chat_template_kwargs=None, trust_env=trust_env, **kwargs)


def _anthropic_url(base_url: str, path: str) -> str:
    """Returns <base>/v1/<path>. A base URL that already ends in /v1 is used as it is."""
    base = base_url.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return f"{base}/{path}"


class AnthropicClient(_BaseHTTPClient):
    """Calls the Anthropic messages API (Claude format): POST /v1/messages with x-api-key and anthropic-version.

    The system prompt is a top-level field. max_tokens is required.
    send_bearer=True also sends the key as a Bearer header. Only loopback servers (oMLX, Ollama) get it, because some local servers check only that header.
    """

    provider = "anthropic"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        max_retries: int = 3,
        backoff_base_s: float = 1.0,
        min_interval_s: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        http_client: httpx.Client | None = None,
        trust_env: bool = False,
        anthropic_version: str = ANTHROPIC_VERSION,
        send_bearer: bool = False,
        disable_thinking: bool = False,
    ) -> None:
        super().__init__(
            base_url=base_url,
            api_key=api_key,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            min_interval_s=min_interval_s,
            clock=clock,
            sleeper=sleeper,
            http_client=http_client,
            trust_env=trust_env,
        )
        self.anthropic_version = str(anthropic_version)
        self.send_bearer = bool(send_bearer)
        # Local thinking models spend the whole token cap on thinking blocks. A local server gets thinking off.
        self.disable_thinking = bool(disable_thinking)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "anthropic-version": self.anthropic_version}
        if self._api_key:
            headers["x-api-key"] = self._api_key
            if self.send_bearer:
                headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def generate(
        self,
        prompt: DeidentifiedPrompt,
        *extra_args: Any,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        if extra_args:
            raise ValueError(
                f"{self.provider} client accepts only a single DeidentifiedPrompt created by build_messages"
            )
        checked = self._validate_prompt_before_send(prompt)
        if int(max_tokens) < 1:
            raise ValueError("max_tokens must be a positive number (the messages format requires it)")
        body = {
            "model": model,
            "max_tokens": int(max_tokens),
            "system": checked.system_prompt,
            "messages": [{"role": "user", "content": checked.user_prompt}],
            "temperature": float(temperature),
        }
        if self.disable_thinking:
            body["thinking"] = {"type": "disabled"}
        url = _anthropic_url(self.base_url, "messages")
        payload, status, latency_s = self._request_json("POST", url, headers=self._headers(), json_body=body)
        if payload.get("type") == "error":
            raise LLMClientError(f"{self.provider} returned an error object")
        blocks = payload.get("content")
        if not isinstance(blocks, list):
            raise LLMClientError(f"{self.provider} response contained no content")
        # Only text blocks are the answer. Thinking blocks and tool blocks are not.
        text = "".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        usage = payload.get("usage") or {}
        in_tok = usage.get("input_tokens")
        out_tok = usage.get("output_tokens")
        total = int(in_tok) + int(out_tok) if in_tok is not None and out_tok is not None else None
        stop = payload.get("stop_reason")
        return LLMResponse(
            text=text,
            model=str(payload.get("model") or model),
            provider=self.provider,
            latency_s=latency_s,
            input_tokens=int(in_tok) if in_tok is not None else None,
            output_tokens=int(out_tok) if out_tok is not None else None,
            total_tokens=total,
            finish_reason=str(stop) if stop is not None else None,
            status_code=status,
        )

    def list_models(self) -> list[str]:
        """Returns the model ids of GET /v1/models. Follows has_more for at most 10 pages."""
        out: list[str] = []
        after: str | None = None
        for _ in range(10):
            url = _anthropic_url(self.base_url, "models") + "?limit=1000"
            if after:
                url += "&after_id=" + quote(after, safe="")
            payload, _, _ = self._request_json("GET", url, headers=self._headers())
            data = payload.get("data") or []
            out += [str(item["id"]) for item in data if isinstance(item, dict) and item.get("id")]
            after = payload.get("last_id")
            if not payload.get("has_more") or not after:
                break
        return out


def validate_custom_base_url(base_url: str) -> bool:
    """Checks the base URL of a custom endpoint. Returns True for a loopback URL (local), False for a cloud URL.

    A cloud URL must use https, so the key and the prompt never travel in clear text. Raises ValueError otherwise.
    """
    raw = str(base_url or "").strip()
    try:
        parsed = urlsplit(raw)
        host = (parsed.hostname or "").lower()
        _ = parsed.port
    except ValueError:
        raise ValueError("custom endpoint needs a valid http(s) base_url") from None
    scheme = parsed.scheme.lower()
    if not host or scheme not in ("http", "https") or parsed.username or parsed.password:
        raise ValueError("custom endpoint needs a valid http(s) base_url without user info")
    if host in _LOCAL_OMLX_LOOPBACK_HOSTS:
        return True
    if scheme != "https":
        raise ValueError("a non-loopback custom endpoint must use https")
    return False


class GeminiClient(_BaseHTTPClient):
    """Calls the Gemini REST API. It sends the API key in a header, never in URLs or logs."""

    provider = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_s: float = 120.0,
        max_retries: int = 3,
        backoff_base_s: float = 1.0,
        min_interval_s: float = 0.5,
        json_mode: bool = False,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not (api_key or "").strip():
            raise ValueError("GEMINI_API_KEY is required for GeminiClient")
        super().__init__(
            base_url=base_url,
            api_key=api_key,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            min_interval_s=min_interval_s,
            clock=clock,
            sleeper=sleeper,
            http_client=http_client,
        )
        self.json_mode = bool(json_mode)

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }

    def generate(
        self,
        prompt: DeidentifiedPrompt,
        *extra_args: Any,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        if extra_args:
            raise ValueError(
                f"{self.provider} client accepts only a single DeidentifiedPrompt created by build_messages"
            )
        checked = self._validate_prompt_before_send(prompt)
        raw_model = str(model or "").strip()
        bare_model = raw_model.removeprefix("models/")
        if not bare_model or not _GEMINI_MODEL_RE.fullmatch(bare_model):
            raise ValueError(f"Invalid Gemini model name: {model!r}")
        model_path = f"models/{bare_model}"
        url = f"{self.base_url}/{model_path}:generateContent"
        gen_cfg: dict[str, Any] = {
            "temperature": float(temperature),
            "maxOutputTokens": int(max_tokens),
        }
        if self.json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        body = {
            "systemInstruction": {"parts": [{"text": checked.system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": checked.user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        payload, status, latency_s = self._request_json("POST", url, headers=self._headers(), json_body=body)
        candidates = payload.get("candidates") or []
        text = ""
        finish_reason: str | None = None
        if candidates:
            first = candidates[0] or {}
            finish_reason = first.get("finishReason")
            parts = ((first.get("content") or {}).get("parts")) or []
            # Skips reasoning parts (thought: true). They are not part of the answer.
            text = "".join(
                str(p.get("text", ""))
                for p in parts
                if isinstance(p, dict) and p.get("thought") is not True
            )
        else:
            prompt_fb = payload.get("promptFeedback") or {}
            finish_reason = prompt_fb.get("blockReason")

        usage = payload.get("usageMetadata") or {}
        in_tok = usage.get("promptTokenCount")
        cand_tok = usage.get("candidatesTokenCount")
        thought_tok = usage.get("thoughtsTokenCount")
        # Reasoning tokens are billed as output tokens.
        if cand_tok is None and thought_tok is None:
            out_tok = None
        else:
            out_tok = int(cand_tok or 0) + int(thought_tok or 0)
        tot_tok = usage.get("totalTokenCount")
        return LLMResponse(
            text=text,
            model=bare_model,
            provider=self.provider,
            latency_s=latency_s,
            input_tokens=int(in_tok) if in_tok is not None else None,
            output_tokens=int(out_tok) if out_tok is not None else None,
            total_tokens=int(tot_tok) if tot_tok is not None else None,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            status_code=status,
        )

    def list_models(self) -> list[str]:
        url = f"{self.base_url}/models"
        payload, _, _ = self._request_json("GET", url, headers=self._headers())
        models = payload.get("models") or []
        out: list[str] = []
        for item in models:
            if isinstance(item, dict) and item.get("name"):
                name = str(item["name"])
                out.append(name.removeprefix("models/"))
        return out


def build_client_for_arm(
    arm_cfg: dict[str, Any],
    providers_cfg: dict[str, Any],
    defaults_cfg: dict[str, Any],
    *,
    env: dict[str, str] | None = None,
    use_dotenv: bool = True,
    http_client: httpx.Client | None = None,
) -> LLMClient:
    """Instantiates the configured client for an arm using runtime environment variables."""
    resolved_env = (
        env
        if env is not None
        else load_rag_env(use_dotenv=use_dotenv, extra_secret_keys=provider_secret_env_names(providers_cfg))
    )
    provider = str(arm_cfg["provider"]).strip().lower()
    place = str(arm_cfg.get("place") or "").strip().lower()
    pcfg = providers_cfg.get(provider) or {}

    timeout_s = float(arm_cfg.get("timeout_s", defaults_cfg.get("timeout_s", 120.0)))
    max_retries = int(arm_cfg.get("max_retries", defaults_cfg.get("max_retries", 3)))
    backoff_base_s = float(arm_cfg.get("backoff_base_s", defaults_cfg.get("backoff_base_s", 1.0)))
    min_interval_s = float(arm_cfg.get("min_interval_s", pcfg.get("min_interval_s", 0.0)))

    if provider == "gemini":
        key_env = str(pcfg.get("api_key_env", "GEMINI_API_KEY"))
        api_key = resolved_env.get(key_env, "")
        base_url = str(arm_cfg.get("base_url") or pcfg.get("base_url") or "https://generativelanguage.googleapis.com/v1beta")
        if place == "local_omlx":
            _validate_local_omlx_base_url(base_url)
        return GeminiClient(
            api_key=api_key,
            base_url=base_url,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            min_interval_s=min_interval_s,
            json_mode=bool(arm_cfg.get("json_mode", False)),
            http_client=http_client,
        )

    if provider == "omlx":
        key_env = str(pcfg.get("api_key_env", "OMLX_API_KEY"))
        url_env = str(pcfg.get("base_url_env", "OMLX_BASE_URL"))
        api_key = resolved_env.get(key_env, "")
        base_url = str(
            arm_cfg.get("base_url")
            or resolved_env.get(url_env)
            or pcfg.get("default_base_url")
            or "http://127.0.0.1:8000/v1"
        )
        _validate_local_omlx_base_url(base_url)
        # Local thinking models spend the whole token cap on reasoning text. Thinking stays off unless the arm turns it on.
        enable_thinking = bool(arm_cfg.get("enable_thinking", defaults_cfg.get("omlx_enable_thinking", False)))
        return OpenAICompatClient(
            base_url=base_url,
            api_key=api_key,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            min_interval_s=min_interval_s,
            http_client=http_client,
            chat_template_kwargs={"enable_thinking": enable_thinking},
        )

    if provider in ("openai", "anthropic"):
        # OpenAI or Anthropic (Claude) format. place local_omlx: loopback only. place custom_api: https cloud endpoint.
        default_env = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
        key_env = str(pcfg.get("api_key_env", default_env))
        api_key = resolved_env.get(key_env, "")
        base_url = str(arm_cfg.get("base_url") or pcfg.get("base_url") or "").strip()
        if not base_url:
            raise ValueError(f"provider {provider!r} needs a base_url")
        if place == "local_omlx":
            _validate_local_omlx_base_url(base_url)
            local = True
        elif place == CUSTOM_PLACE:
            local = validate_custom_base_url(base_url)
        else:
            raise ValueError(f"provider {provider!r} needs place local_omlx or {CUSTOM_PLACE}")
        common = dict(
            base_url=base_url,
            api_key=api_key,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            min_interval_s=min_interval_s,
            http_client=http_client,
            # A shell proxy must never carry loopback traffic off the machine.
            trust_env=not local,
        )
        if provider == "openai":
            return OpenAIFormatClient(**common)
        return AnthropicClient(**common, send_bearer=local, disable_thinking=local)

    raise ValueError(f"Unsupported RAG provider: {provider!r}")


def list_provider_models(
    provider: str,
    providers_cfg: dict[str, Any],
    defaults_cfg: dict[str, Any],
    *,
    base_url: str | None = None,
    env: dict[str, str] | None = None,
    use_dotenv: bool = True,
    http_client: httpx.Client | None = None,
) -> list[str]:
    """Lists available model IDs from a configured provider endpoint."""
    arm_stub: dict[str, Any] = {"provider": provider}
    if base_url:
        arm_stub["base_url"] = base_url
    client = build_client_for_arm(
        arm_stub,
        providers_cfg,
        defaults_cfg,
        env=env,
        use_dotenv=use_dotenv,
        http_client=http_client,
    )
    try:
        return client.list_models()
    finally:
        if http_client is None and hasattr(client, "close"):
            client.close()
