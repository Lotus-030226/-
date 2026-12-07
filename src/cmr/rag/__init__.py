"""Provides the RAG report-generation experiment: corpus, numpy cosine store, prompts, clients, runner and evaluation."""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BgeM3Embedder": ("cmr.rag.index", "BgeM3Embedder"),
    "DeidentifiedPrompt": ("cmr.rag.prompt", "DeidentifiedPrompt"),
    "Embedder": ("cmr.rag.index", "Embedder"),
    "GeminiClient": ("cmr.rag.clients", "GeminiClient"),
    "HashingEmbedder": ("cmr.rag.index", "HashingEmbedder"),
    "INPUT_LEVELS": ("cmr.rag.prompt", "INPUT_LEVELS"),
    "LLMClient": ("cmr.rag.clients", "LLMClient"),
    "LLMClientError": ("cmr.rag.clients", "LLMClientError"),
    "LLMResponse": ("cmr.rag.clients", "LLMResponse"),
    "OpenAICompatClient": ("cmr.rag.clients", "OpenAICompatClient"),
    "PageText": ("cmr.rag.corpus", "PageText"),
    "ParsedReport": ("cmr.rag.prompt", "ParsedReport"),
    "Passage": ("cmr.rag.corpus", "Passage"),
    "RateLimiter": ("cmr.rag.clients", "RateLimiter"),
    "RetrievedPassage": ("cmr.rag.index", "RetrievedPassage"),
    "SecretRedactingFilter": ("cmr.rag.clients", "SecretRedactingFilter"),
    "VectorIndex": ("cmr.rag.index", "VectorIndex"),
    "bootstrap_rate_ci": ("cmr.rag.evaluate", "bootstrap_rate_ci"),
    "build_client_for_arm": ("cmr.rag.clients", "build_client_for_arm"),
    "build_corpus": ("cmr.rag.corpus", "build_corpus"),
    "build_index": ("cmr.rag.index", "build_index"),
    "build_messages": ("cmr.rag.prompt", "build_messages"),
    "build_query_from_case": ("cmr.rag.index", "build_query_from_case"),
    "check_non_rag_citations": ("cmr.rag.evaluate", "check_non_rag_citations"),
    "check_number_consistency": ("cmr.rag.evaluate", "check_number_consistency"),
    "check_rag_citations": ("cmr.rag.evaluate", "check_rag_citations"),
    "chunk_pages": ("cmr.rag.corpus", "chunk_pages"),
    "deidentify_case": ("cmr.rag.prompt", "deidentify_case"),
    "deidentify_case_id": ("cmr.rag.prompt", "deidentify_case_id"),
    "detect_heading": ("cmr.rag.corpus", "detect_heading"),
    "detect_refusal": ("cmr.rag.prompt", "detect_refusal"),
    "discover_corpus_files": ("cmr.rag.corpus", "discover_corpus_files"),
    "evaluate_arm_records": ("cmr.rag.evaluate", "evaluate_arm_records"),
    "evaluate_experiment": ("cmr.rag.evaluate", "evaluate_experiment"),
    "evaluate_retrieval": ("cmr.rag.evaluate", "evaluate_retrieval"),
    "extract_case_numbers": ("cmr.rag.evaluate", "extract_case_numbers"),
    "extract_document_pages": ("cmr.rag.corpus", "extract_document_pages"),
    "extract_pdf_pages": ("cmr.rag.corpus", "extract_pdf_pages"),
    "format_summary_markdown": ("cmr.rag.evaluate", "format_summary_markdown"),
    "get_registered_salts": ("cmr.rag.clients", "get_registered_salts"),
    "get_registered_secrets": ("cmr.rag.clients", "get_registered_secrets"),
    "holm_correction": ("cmr.rag.evaluate", "holm_correction"),
    "list_provider_models": ("cmr.rag.clients", "list_provider_models"),
    "load_arms_config": ("cmr.rag.run", "load_arms_config"),
    "load_cases_jsonl": ("cmr.rag.run", "load_cases_jsonl"),
    "load_passages_jsonl": ("cmr.rag.corpus", "load_passages_jsonl"),
    "load_rag_env": ("cmr.rag.clients", "load_rag_env"),
    "make_cases": ("cmr.rag.run", "make_cases"),
    "mcnemar_test": ("cmr.rag.evaluate", "mcnemar_test"),
    "normalize_candidate_group": ("cmr.rag.prompt", "normalize_candidate_group"),
    "parse_and_repair_json": ("cmr.rag.prompt", "parse_and_repair_json"),
    "prepare_case_input": ("cmr.rag.prompt", "prepare_case_input"),
    "redact_secrets": ("cmr.rag.clients", "redact_secrets"),
    "register_log_secret": ("cmr.rag.clients", "register_log_secret"),
    "register_salt_secret": ("cmr.rag.clients", "register_salt_secret"),
    "resolve_embedder": ("cmr.rag.index", "resolve_embedder"),
    "run_arm": ("cmr.rag.run", "run_arm"),
    "save_passages_jsonl": ("cmr.rag.corpus", "save_passages_jsonl"),
    "scan_prompt_text": ("cmr.rag.prompt", "scan_prompt_text"),
    "wilson_rate_ci": ("cmr.rag.evaluate", "wilson_rate_ci"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def __dir__() -> list[str]:
    return sorted(__all__)
