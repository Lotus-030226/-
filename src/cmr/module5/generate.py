"""Generates the module 5 draft (team spec 2026-12-03, section 2).

Flow:
- Validate and de-identify the input.
- Retrieve four guideline passages.
- Build the sealed prompt.
- Call the local oMLX model.
- Check the text. Retry once on a failed check.
- Return the dict of spec section 4.

The function never raises. It never returns a text that failed the check.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping

from cmr.module5.check import RULES, failed_rules, retry_feedback, run_checks
from cmr.module5.docs_titles import full_title
from cmr.module5.inputs import DeidFailure, prepare_input
from cmr.module5.prompt import build_prompt
from cmr.paths import PROJECT_ROOT

logger = logging.getLogger("cmr.module5")

TOP_K = 4
MAX_ATTEMPTS = 2  # first call plus one retry
DEADLINE_S = 80.0  # default CLI budget for retrieval and all calls; the web app passes its own deadline_s
MIN_DEADLINE_S, MAX_DEADLINE_S = 20.0, 1800.0  # the module refuses a deadline_s outside this range
MIN_CALL_S = 10.0  # the module starts no call with less time left than this
RETRY_FACTOR = 1.3  # the retry needs about this many times the first call time
MAX_OUTPUT_TOKENS = 2048  # default cap of one reply; the web app may pass max_tokens up to MAX_TOKENS_LIMIT
MIN_TOKENS_LIMIT, MAX_TOKENS_LIMIT = 512, 8192
DEFAULT_ARM = "D"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "data" / "rag" / "index"

_now = time.monotonic  # tests replace this clock
_INDEX_CACHE: dict[tuple[str, int, int], Any] = {}

ClientFactory = Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], Any]
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>|<think>[\s\S]*$", re.IGNORECASE)


def _result(
    status: str,
    note: str,
    *,
    text: str | None = None,
    citations: list[dict[str, str]] | None = None,
    model: str | None = None,
    prompt: str | None = None,
    checks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "note": note,
        "text": text,
        "citations": citations or [],
        "model": model,
        "prompt": prompt,
        "checks": checks or [],
    }


def _failed(note: str, **kw: Any) -> dict[str, Any]:
    return _result("failed", note, **kw)


def _default_client_factory(arm_cfg: dict[str, Any], providers: dict[str, Any], defaults: dict[str, Any]) -> Any:
    from cmr.rag.clients import build_client_for_arm

    return build_client_for_arm(arm_cfg, providers, defaults)


CLOUD_ARMS = {("gemini", "gemini_api"), ("openai", "custom_api"), ("anthropic", "custom_api")}
# Local arms use a loopback server in OpenAI format (omlx, openai) or Anthropic (Claude) format (anthropic).
LOCAL_PROVIDERS = frozenset({"omlx", "openai", "anthropic"})


def _check_arm(arm: str, cfg: Mapping[str, Any], allow_cloud: bool = False) -> tuple[dict[str, Any] | None, str | None]:
    """Returns (arm config, None) for a usable arm with RAG, else (None, reason).

    Default: a local arm only (place local_omlx; OpenAI or Claude format on a loopback server).
    allow_cloud=True also accepts a Gemini API arm or a custom cloud endpoint arm.
    Only the web adapter sets it, after its free-text scan and the user's consent (user decision 2026-12-06).
    The CLI never sets it.
    """
    arms = cfg.get("arms") or {}
    arm_cfg = arms.get(arm)
    if not isinstance(arm_cfg, Mapping):
        return None, f"arm {arm!r} is not in the config"
    provider = str(arm_cfg.get("provider", "")).strip().lower()
    place = str(arm_cfg.get("place", "")).strip().lower()
    local = provider in LOCAL_PROVIDERS and place == "local_omlx"
    cloud = allow_cloud and (provider, place) in CLOUD_ARMS
    if not (local or cloud):
        return None, f"arm {arm!r} is not a local oMLX arm (provider={provider!r}, place={place!r}); module 5 is local only"
    if arm_cfg.get("enable_thinking"):
        return None, f"arm {arm!r} turns thinking on; module 5 needs thinking off (the time budget is short)"
    if arm_cfg.get("rag") is not True:
        return None, f"arm {arm!r} has no RAG; module 5 needs retrieval"
    return dict(arm_cfg), None


def _open_index(index_dir: Path, defaults: Mapping[str, Any]) -> Any:
    from cmr.rag.index import DEFAULT_EMBEDDING_MODEL, VectorIndex, resolve_embedder

    manifest_file = index_dir / "index_manifest.json"
    if not manifest_file.is_file():
        raise FileNotFoundError("index manifest missing; run 'cmr rag build-index' first")
    # The index and the embedder (bge-m3 loads in seconds) stay in memory between calls.
    stat = manifest_file.stat()
    cache_key = (str(index_dir.resolve()), stat.st_mtime_ns, stat.st_size)
    cached = _INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    model = str(manifest.get("embedding_model") or defaults.get("embedding_model", DEFAULT_EMBEDDING_MODEL))
    revision = manifest.get("embedding_revision") or defaults.get("embedding_revision")
    index = VectorIndex(index_dir, embedder=resolve_embedder(model, revision=revision))
    _INDEX_CACHE.clear()
    _INDEX_CACHE[cache_key] = index
    return index


def _scan(candidates: list[Any]) -> tuple[list[Any], int]:
    """Drops a passage that fails the prompt scan. Returns (kept, number dropped)."""
    from cmr.rag.clients import get_registered_salts, get_registered_secrets
    from cmr.rag.prompt import scan_passage_text

    salts, secrets = get_registered_salts(), get_registered_secrets()
    kept: list[Any] = []
    dropped = 0
    for passage in candidates:
        if sum(scan_passage_text(passage, salts=salts, secrets=secrets).values()) > 0:
            dropped += 1
        else:
            kept.append(passage)
    return kept, dropped


def _retrieve(index: Any, query: str) -> tuple[list[Any], int]:
    """Retrieves in dense mode with the retrieval_query of the team. Returns (passages, number dropped)."""
    return _scan(list(index.query(query, top_k=TOP_K)))


def _retrieve_hybrid(index: Any, clean: Mapping[str, Any]) -> tuple[list[Any], int, dict[str, Any]]:
    """Retrieves in hybrid mode and fuses the queries by RRF.

    The fused queries are the team query (dense only) and English category queries (dense and BM25).
    The English queries come from the structured fields only (cmr.module5.queries). Returns (passages, dropped, trace).
    """
    from cmr.module5.queries import build_queries
    from cmr.rag.retrieve import RetrievalConfig, retrieve_multi

    queries = [(clean["retrieval_query"], "team", "dense"), *build_queries(clean)]
    candidates, info = retrieve_multi(queries, index, RetrievalConfig.from_yaml().with_changes(top_k=TOP_K), top_k=TOP_K)
    kept, dropped = _scan(candidates)
    return kept, dropped, {"mode": "hybrid", **info}


def _clean_reply(raw: str) -> str:
    text = _THINK_RE.sub("", raw or "").replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def _short_error(exc: BaseException) -> str:
    from cmr.rag.clients import redact_secrets

    return f"{type(exc).__name__}: {redact_secrets(str(exc))[:120]}"


def generate(
    module5_input: dict,
    *,
    index_dir: str | Path | None = None,
    arm: str = DEFAULT_ARM,
    client_factory: ClientFactory | None = None,
    config_path: str | Path | None = None,
    debug: bool = False,
    retrieval: str = "hybrid",
    allow_cloud: bool = False,
    deadline_s: float | None = None,
    max_tokens: int | None = None,
) -> dict:
    """Writes the conclusion and advice draft for one module5_input.

    Returns a dict with the keys status ("done", "skipped" or "failed"), note, text, citations, model (spec section 4).
    The dict also holds prompt (the full text sent to the model) and checks (the conformance results).
    It does not raise.

    debug=True adds the key last_text: the last text the model wrote, also when it failed the checks.
    That text is NOT checked. It may hold a diagnosis or a wrong number.
    Developers use it to read what the model wrote. Never pass debug=True from the web page. Never show last_text to a user.
    The web adapter must call generate with fixed arguments.
    It must never forward a request parameter (debug, arm, index_dir, config_path, retrieval).
    With debug=False (the default) the key is never in the result.
    allow_cloud=True accepts a Gemini API arm (web adapter only; the default stays local only).
    deadline_s is the time budget for retrieval and all calls (default DEADLINE_S, the CLI value).
    max_tokens is the output cap of one reply (default MAX_OUTPUT_TOKENS; range MIN_TOKENS_LIMIT to MAX_TOKENS_LIMIT).
    """
    trace: dict[str, Any] = {}
    try:
        result = _generate(
            module5_input,
            index_dir=index_dir,
            arm=arm,
            client_factory=client_factory,
            config_path=config_path,
            trace=trace,
            retrieval=retrieval,
            allow_cloud=allow_cloud,
            deadline_s=deadline_s,
            max_tokens=max_tokens,
        )
    except Exception as exc:  # The function never raises into the web page.
        logger.error("module5 generate failed: %s", type(exc).__name__)
        result = _failed(f"未預期的錯誤：{type(exc).__name__}")
    if debug:
        result["last_text"] = trace.get("last_text")
    return result


def _generate(
    module5_input: Any,
    *,
    index_dir: str | Path | None,
    arm: str,
    client_factory: ClientFactory | None,
    config_path: str | Path | None,
    trace: dict[str, Any],
    retrieval: str = "hybrid",
    allow_cloud: bool = False,
    deadline_s: float | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    started = _now()
    if not isinstance(module5_input, Mapping):
        return _failed("module5_input 不是物件")
    try:
        deadline = DEADLINE_S if deadline_s is None else float(deadline_s)
    except (TypeError, ValueError):
        return _failed("deadline_s 不是數字")
    if not MIN_DEADLINE_S <= deadline <= MAX_DEADLINE_S:
        return _failed(f"deadline_s 必須介於 {MIN_DEADLINE_S:.0f} 與 {MAX_DEADLINE_S:.0f} 秒")
    if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int)
                                   or not MIN_TOKENS_LIMIT <= max_tokens <= MAX_TOKENS_LIMIT):
        return _failed(f"max_tokens 必須是 {MIN_TOKENS_LIMIT} 到 {MAX_TOKENS_LIMIT} 的整數")

    # 1. Handles the input.
    assessable = module5_input.get("assessable")
    if assessable is False:
        reasons = module5_input.get("not_assessable_reasons")
        reason_text = "；".join(str(r)[:200] for r in reasons[:3]) if isinstance(reasons, list) and reasons else "未提供原因"
        return _result("skipped", f"不可評估：{reason_text}")
    if assessable is not True:
        return _failed("module5_input.assessable 不是布林值")
    try:
        clean, replaced = prepare_input(module5_input)
    except DeidFailure as exc:
        return _failed(f"輸入無法使用：{exc}")

    # 2. Picks the arm. It is local oMLX only, unless the web adapter allows a cloud arm.
    from cmr.rag.run import load_arms_config

    try:
        cfg = load_arms_config(config_path)
    except (OSError, ValueError) as exc:
        return _failed(f"設定檔無法讀取：{type(exc).__name__}")
    arm_cfg, reason = _check_arm(str(arm), cfg, allow_cloud=allow_cloud)
    if arm_cfg is None:
        return _failed(f"拒絕使用此 arm：{reason}")
    defaults = dict(cfg.get("defaults") or {})
    providers = dict(cfg.get("providers") or {})

    # 3. Retrieves the passages.
    if retrieval not in ("hybrid", "dense"):
        return _failed(f"retrieval 必須是 hybrid 或 dense，收到 {retrieval!r}")
    root = Path(index_dir) if index_dir is not None else DEFAULT_INDEX_DIR
    try:
        index = _open_index(root, defaults)
        if retrieval == "dense":
            passages, dropped = _retrieve(index, clean["retrieval_query"])
            trace["retrieval"] = {"mode": "dense", "tags": ["team"], "passage_ids": [p.passage_id for p in passages]}
        else:
            passages, dropped, trace["retrieval"] = _retrieve_hybrid(index, clean)
    except Exception as exc:
        return _failed(f"檢索失敗：{_short_error(exc)}")
    if not passages:
        return _failed("未檢索到相關指引段落")
    citations = [
        {"source": full_title(p.doc_id), "section": p.heading.replace("\n", " "), "page": str(p.page)}
        for p in passages
    ]
    passage_texts = [p.text for p in passages]

    # 4. Sets the generation. The code builds a client per attempt, so each call gets the time that is left.
    factory = client_factory or _default_client_factory
    model_id = str(arm_cfg["model"])
    temperature = float(arm_cfg.get("temperature", defaults.get("temperature", 0.0)))
    if max_tokens is None:
        max_tokens = min(int(arm_cfg.get("max_tokens", defaults.get("max_tokens", MAX_OUTPUT_TOKENS))), MAX_OUTPUT_TOKENS)
    arm_provider = str(arm_cfg.get("provider", "")).strip().lower()
    arm_place = str(arm_cfg.get("place", "")).strip().lower()
    if arm_place == "local_omlx":
        where = {"omlx": "oMLX 本機", "openai": "本機，OpenAI 格式", "anthropic": "本機，Claude 格式"}[arm_provider]
    elif arm_provider == "gemini":
        where = "Gemini API 雲端"
    else:
        where = "自訂端點 雲端，" + ("OpenAI 格式" if arm_provider == "openai" else "Claude 格式")
    model_label = f"{model_id}（{where}，arm {arm}）"
    titles = [c["source"] for c in citations]

    from cmr.rag.clients import get_registered_salts, get_registered_secrets

    salts, secrets = get_registered_salts(), get_registered_secrets()
    feedback: str | None = None
    prompt_text = ""
    results: list[dict[str, Any]] = []
    first_call_s = 0.0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        remaining = deadline - (_now() - started)
        needed = MIN_CALL_S if attempt == 1 else max(MIN_CALL_S, RETRY_FACTOR * first_call_s)
        if remaining < needed:
            what = "生成" if attempt == 1 else "重試"
            return _failed(
                f"時間不足，未{what}（剩 {max(remaining, 0):.0f} 秒，時間上限 {deadline:.0f} 秒）；"
                + ("上一版未通過檢查：" + "、".join(failed_rules(results)) if results else "檢索已用掉大部分時間"),
                prompt=prompt_text,
                checks=results,
            )
        try:
            prompt = build_prompt(clean, passages, retry_feedback=feedback, salts=salts, secrets=secrets)
        except ValueError as exc:
            return _failed(f"提示詞未通過去識別化檢查：{_short_error(exc)}")
        prompt_text = f"[system]\n{prompt.system_prompt}\n\n[user]\n{prompt.user_prompt}"
        # Local calls do not retry inside the client, because a retry would use the deadline. Thinking stays off.
        run_cfg = dict(arm_cfg)
        run_cfg["timeout_s"] = max(1.0, min(float(run_cfg.get("timeout_s", defaults.get("timeout_s", remaining))), remaining))
        run_cfg["max_retries"] = 0
        run_cfg["enable_thinking"] = False
        try:
            client = factory(run_cfg, providers, defaults)
        except Exception as exc:
            return _failed(f"LLM 用戶端無法建立：{_short_error(exc)}")
        try:
            if str(getattr(client, "provider", "omlx")).lower() != arm_provider:
                return _failed("拒絕使用與 arm 不符的用戶端（預設只用本機模型）")
            call_started = _now()
            try:
                response = client.generate(prompt, model=model_id, temperature=temperature, max_tokens=max_tokens)
            except Exception as exc:
                return _failed(f"LLM 呼叫失敗：{_short_error(exc)}", prompt=prompt_text)
            if attempt == 1:
                first_call_s = _now() - call_started
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # Closing must not hide the result.
                    pass
        text = _clean_reply(getattr(response, "text", ""))
        trace["last_text"] = text
        results = run_checks(
            text,
            clean,
            n_citations=len(citations),
            passages=passage_texts,
            finish_reason=getattr(response, "finish_reason", None),
            titles=titles,
        )
        bad = failed_rules(results)
        if not bad:
            note = f"RAG 檢索 {len(passages)} 段，生成成功，檢查 {len(RULES)} 項全部通過"
            if attempt > 1:
                note += "（重試 1 次）"
            if replaced or dropped:
                note += f"；輸入遮蔽 {replaced} 處，丟棄段落 {dropped} 段"
            note += f"；耗時 {_now() - started:.1f} 秒"
            return _result(
                "done", note, text=text, citations=citations, model=model_label, prompt=prompt_text, checks=results
            )
        feedback = retry_feedback(results)
    return _failed(
        "生成文字未通過檢查：" + "、".join(bad) + "（已重試 1 次，文字不採用）",
        prompt=prompt_text,
        checks=results,
    )
